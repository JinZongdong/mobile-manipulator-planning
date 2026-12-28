"""Post-freeze closed-loop entry point with structured failure reporting.

This wrapper intentionally leaves the frozen 2026-10-08 ``main.py`` intact.
It reuses the same robot, planner, controller, and simulation, while adding the
V2 failure taxonomy and explicit recovery-policy records.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time

import mujoco
import numpy as np

import main as frozen_main
from config import MIN_BLOB_AREA
from control import Controller as FrozenController
from failure_taxonomy import (annotate_records, last_failure,
                              reset_failure_context, structured_failure_reason)
from mechanics import MechanicsProfile
from perception import Perception as FrozenPerception
from sim import DYNAMICS_SAMPLE_EVERY, SimEnv as FrozenSimEnv


_frozen_parking_candidates = frozen_main._parking_candidates
_frozen_navigate_to = frozen_main.navigate_to
_frozen_run_single = frozen_main._run_single
_frozen_geometric_search = frozen_main._plan_geometric_remaining_mission
_frozen_full_transition = frozen_main._full_task_transition
_frozen_choose_target = frozen_main.choose_target
_frozen_fastest_feasible = MechanicsProfile.fastest_feasible_primitive
_v2_experiment_label = "closed_loop_v2_default"
_v2_speed_scales = None
_v2_feedback_events = []
_active_mission_plan = None


def _configure_v2_cli():
    """Consume V2-only controls before handing arguments to frozen main."""
    global _v2_experiment_label, _v2_speed_scales
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--v2-experiment-label", default=_v2_experiment_label)
    parser.add_argument("--v2-speed-scales", default="")
    known, remaining = parser.parse_known_args(sys.argv[1:])
    _v2_experiment_label = str(known.v2_experiment_label)
    if known.v2_speed_scales:
        values = tuple(float(item) for item in known.v2_speed_scales.split(","))
        if not values or any(value <= 0.0 or value > 1.0 for value in values):
            parser.error("--v2-speed-scales 必须是(0,1]内的逗号分隔数值")
        _v2_speed_scales = values

        def fastest_with_registered_scales(self, distance_m, delta_yaw_rad,
                                           pivot=False, speed_scales=None):
            return _frozen_fastest_feasible(
                self, distance_m, delta_yaw_rad, pivot=pivot,
                speed_scales=_v2_speed_scales)

        MechanicsProfile.fastest_feasible_primitive = fastest_with_registered_scales
    sys.argv = [sys.argv[0], *remaining]


class V2SimEnv(FrozenSimEnv):
    """Add transport-relative payload telemetry without changing the model.

    The frozen environment already records wheel/contact quantities at every
    physics step.  V2 additionally samples payload pose and gripper contact at
    the same dynamics cadence while ``carry_on`` is active.  This makes a
    physical-vs-assisted transport comparison report drift and drop evidence,
    rather than inferring success only from the final placement.
    """

    def _reset_dynamics_summary(self):
        super()._reset_dynamics_summary()
        self._payload_transport_segments = []
        self._active_payload_transport = None

    def randomize_blocks(self, rng):
        """Reuse an exact seed-state layout across matched V2 methods.

        Layout generation itself performs repeated path checks and is much
        slower than restoring the resulting initial block poses.  The cache is
        keyed by the complete NumPy generator state and scene hash, and the
        post-generation RNG state is restored too, so using it is semantically
        equivalent to regenerating the layout.
        """
        state_before = rng.bit_generator.state
        signature = hashlib.sha256(json.dumps(
            state_before, sort_keys=True).encode("utf-8")).hexdigest()
        root = frozen_main.pathlib.Path(__file__).resolve().parent
        cache_dir = root / "output" / "research" / "data" / "layout_cache_v2"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{signature}.json"
        scene_hash = hashlib.sha256(
            (root / "scene.xml").read_bytes()).hexdigest()
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("scene_sha256") != scene_hash:
                raise RuntimeError(f"layout cache scene mismatch: {cache_path}")
            for color, xy in cached["block_xy_m"].items():
                qpos = self.data.qpos[self.block_qpos[color]].copy()
                qpos[:3] = (float(xy[0]), float(xy[1]), 0.05)
                qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
                self.data.qpos[self.block_qpos[color]] = qpos
            rng.bit_generator.state = cached["rng_state_after"]
            mujoco.mj_forward(self.model, self.data)
            self._v2_layout_cache_status = "restored"
            print(f"[layout-cache] restored {signature[:12]}")
            return
        super().randomize_blocks(rng)
        payload = {
            "schema_version": 1,
            "generator": rng.bit_generator.__class__.__name__,
            "rng_state_before_sha256": signature,
            "rng_state_after": rng.bit_generator.state,
            "scene_sha256": scene_hash,
            "block_xy_m": {
                color: [float(value) for value in self.block_pos(color)[:2]]
                for color in ("red", "blue", "yellow")
            },
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                              encoding="utf-8")
        self._v2_layout_cache_status = "generated_and_cached"
        print(f"[layout-cache] generated {signature[:12]}")

    def carry_on(self, color, offset=None, *, grasp_verified=False):
        super().carry_on(color, offset, grasp_verified=grasp_verified)
        state = self.grasp_state(color)
        self._active_payload_transport = {
            "color": color,
            "carry_mode": self.carry_mode,
            "initial_relative_pos_m": [float(v) for v in state["relative_pos"]],
            "initial_relative_quat": [float(v) for v in state["relative_quat"]],
            "samples": 0,
            "bilateral_contact_samples": 0,
            "floor_contact_while_tool_high_samples": 0,
            "max_relative_translation_drift_m": 0.0,
            "max_relative_rotation_drift_deg": 0.0,
            "max_grip_center_distance_m": 0.0,
            "drop_event": False,
        }

    def _sample_payload_transport(self):
        active = self._active_payload_transport
        if active is None or self._carry is None:
            return
        state = self.grasp_state(active["color"])
        rel_pos = np.asarray(state["relative_pos"], dtype=float)
        rel0 = np.asarray(active["initial_relative_pos_m"], dtype=float)
        q = np.asarray(state["relative_quat"], dtype=float)
        q0 = np.asarray(active["initial_relative_quat"], dtype=float)
        dot = float(np.clip(abs(np.dot(q, q0)), 0.0, 1.0))
        angle_deg = float(np.degrees(2.0 * np.arccos(dot)))
        drift = float(np.linalg.norm(rel_pos - rel0))
        grip_distance = float(np.linalg.norm(
            np.asarray(state["block_pos"], dtype=float) -
            np.asarray(state["grip_pos"], dtype=float)))
        touch = state["touch"]
        bilateral = bool(touch["left"] > 1e-6 and touch["right"] > 1e-6)
        tool_high_floor = bool(
            state["floor_contact"] and float(state["grip_pos"][2]) > 0.14)
        active["samples"] += 1
        active["bilateral_contact_samples"] += int(bilateral)
        active["floor_contact_while_tool_high_samples"] += int(tool_high_floor)
        active["max_relative_translation_drift_m"] = max(
            active["max_relative_translation_drift_m"], drift)
        active["max_relative_rotation_drift_deg"] = max(
            active["max_relative_rotation_drift_deg"], angle_deg)
        active["max_grip_center_distance_m"] = max(
            active["max_grip_center_distance_m"], grip_distance)
        # Ground contact while the commanded tool is clearly above the placing
        # surface is direct evidence that the payload was no longer carried.
        active["drop_event"] = bool(active["drop_event"] or tool_high_floor)

    def step(self, n=1):
        for _ in range(int(n)):
            super().step(1)
            if self._step_count % DYNAMICS_SAMPLE_EVERY == 0:
                self._sample_payload_transport()

    def _finalize_payload_transport(self):
        active = self._active_payload_transport
        if active is None:
            return
        samples = int(active["samples"])
        active["bilateral_contact_fraction"] = (
            active["bilateral_contact_samples"] / samples if samples else None)
        active["measurement_time_s"] = float(
            samples * DYNAMICS_SAMPLE_EVERY * self.model.opt.timestep)
        self._payload_transport_segments.append(dict(active))
        self._active_payload_transport = None

    def carry_off(self):
        self._sample_payload_transport()
        self._finalize_payload_transport()
        super().carry_off()

    def dynamics_summary(self):
        result = super().dynamics_summary()
        result["layout_cache_status"] = getattr(
            self, "_v2_layout_cache_status", "not_used")
        segments = [dict(item) for item in self._payload_transport_segments]
        if self._active_payload_transport is not None:
            active = dict(self._active_payload_transport)
            samples = int(active["samples"])
            active["bilateral_contact_fraction"] = (
                active["bilateral_contact_samples"] / samples if samples else None)
            active["measurement_time_s"] = float(
                samples * DYNAMICS_SAMPLE_EVERY * self.model.opt.timestep)
            segments.append(active)
        result["payload_transport"] = {
            "sampling_period_s": float(
                DYNAMICS_SAMPLE_EVERY * self.model.opt.timestep),
            "segments": segments,
            "drop_event_count": sum(int(item["drop_event"]) for item in segments),
            "max_relative_translation_drift_m": max(
                (float(item["max_relative_translation_drift_m"])
                 for item in segments), default=None),
            "max_relative_rotation_drift_deg": max(
                (float(item["max_relative_rotation_drift_deg"])
                 for item in segments), default=None),
        }
        return result


class V2Perception(FrozenPerception):
    """Retry a transient miss once and expose the feedback event in reports."""

    def detect_pixel(self, rgb, color):
        if color != "blue":
            return super().detect_pixel(rgb, color)
        # Pilot diagnosis showed that global brightening moves half of the blue
        # block pixels just outside the frozen hue/saturation window.  Merely
        # widening the window makes the blue chassis the largest component.
        # Use the smallest successful expansion and reject components larger
        # than a block can occupy under the fixed calibrated camera.
        hsv = frozen_main.cv2.cvtColor(rgb, frozen_main.cv2.COLOR_RGB2HSV)
        mask = frozen_main.cv2.inRange(
            hsv, np.asarray((90, 60, 60), dtype=np.uint8),
            np.asarray((140, 255, 255), dtype=np.uint8))
        kernel = frozen_main.cv2.getStructuringElement(
            frozen_main.cv2.MORPH_ELLIPSE, (5, 5))
        mask = frozen_main.cv2.morphologyEx(
            mask, frozen_main.cv2.MORPH_OPEN, kernel)
        mask = frozen_main.cv2.morphologyEx(
            mask, frozen_main.cv2.MORPH_CLOSE, kernel)
        contours, _ = frozen_main.cv2.findContours(
            mask, frozen_main.cv2.RETR_EXTERNAL,
            frozen_main.cv2.CHAIN_APPROX_SIMPLE)
        candidates = [contour for contour in contours
                      if MIN_BLOB_AREA <=
                      frozen_main.cv2.contourArea(contour) <= 800.0]
        if not candidates:
            return None
        contour = max(candidates, key=frozen_main.cv2.contourArea)
        area = float(frozen_main.cv2.contourArea(contour))
        moments = frozen_main.cv2.moments(contour)
        u = moments["m10"] / max(moments["m00"], 1e-6)
        v = moments["m01"] / max(moments["m00"], 1e-6)
        return u, v, area

    def locate(self, rgb, color, plane_z=frozen_main.BLOCK_TOP):
        result = super().locate(rgb, color, plane_z=plane_z)
        if result is not None or self.env.renderer is None:
            return result
        _v2_feedback_events.append({
            "event": "target_rgb_miss", "color": color,
            "action": "immediate_reobserve", "recovered": None,
        })
        result = super().locate(self.env.render(), color, plane_z=plane_z)
        _v2_feedback_events[-1]["recovered"] = result is not None
        print(f"[feedback] {color} 首帧未检出，立即复观："
              f"{'恢复' if result is not None else '仍未检出'}")
        return result

    def locate_zone(self, rgb, color, plane_z):
        result = super().locate_zone(rgb, color, plane_z)
        if result is not None or self.env.renderer is None:
            return result
        _v2_feedback_events.append({
            "event": "zone_rgb_miss", "color": color,
            "action": "immediate_reobserve", "recovered": None,
        })
        result = super().locate_zone(self.env.render(), color, plane_z)
        _v2_feedback_events[-1]["recovered"] = result is not None
        print(f"[feedback] {color} 区域首帧未检出，立即复观："
              f"{'恢复' if result is not None else '仍未检出'}")
        return result


def _expanded_parking_candidates(env, gmap, target_xy, start_xy=None,
                                 start_yaw=None, arm_limit_deg=55.0,
                                 planner_mode="astar",
                                 full_collision_check=False,
                                 fast_search=False):
    """Recovery search that refines more than the legacy top-three candidates.

    The frozen state-lattice path first ranks candidates geometrically and only
    refines the best three.  When those three are mechanically infeasible, a
    farther but valid parking pose can be missed.  V2 uses this broader search
    only after a recorded pick-navigation failure.
    """
    if planner_mode not in ("lattice", "hybrid", "stable", "ustable", "zmp"):
        return _frozen_parking_candidates(
            env, gmap, target_xy, start_xy, start_yaw, arm_limit_deg,
            planner_mode, full_collision_check, fast_search)
    if start_xy is None:
        pos, yaw = env.chassis_pose()
        origin = tuple(float(v) for v in pos[:2])
    else:
        origin = tuple(float(v) for v in start_xy)
        yaw = env.chassis_yaw() if env is not None else 0.0
    if start_yaw is not None:
        yaw = float(start_yaw)
    rough = _frozen_parking_candidates(
        env, gmap, target_xy, origin, yaw, arm_limit_deg,
        "astar", full_collision_check, False)
    refined = []
    for geometric_score, xy in rough[:12]:
        path = gmap.plan(origin, xy, yaw, planner=planner_mode)
        if path is None:
            continue
        route_score = gmap.route_cost(path, yaw)
        if not np.isfinite(route_score):
            continue
        refined.append((float(route_score + 0.05 * geometric_score), xy))
        if fast_search and len(refined) >= 4:
            break
    print(f"[recovery] 扩展停车位搜索：几何候选 {min(len(rough), 12)} 个，"
          f"力学可行 {len(refined)} 个")
    return sorted(refined, key=lambda item: item[0])


def _navigate_to_v2(*args, **kwargs):
    global _active_mission_plan
    env = args[0] if args else kwargs.get("env")
    forced_spot = None
    forced_yaw = None
    if (_active_mission_plan and
            _active_mission_plan.get("execution_route_check", {}).get("passed")):
        delivery_leg = bool(getattr(env, "holding", False))
        key = "drop_spot" if delivery_leg else "pick_spot"
        value = _active_mission_plan.get(key)
        if value is not None:
            forced_spot = tuple(float(v) for v in value)
            yaw_key = ("delivery_goal_yaw_rad" if delivery_leg else
                       "pick_goal_yaw_rad")
            forced_yaw = (_active_mission_plan.get("execution_route_check") or {}).get(
                yaw_key)
    if forced_spot is not None:
        previous = frozen_main._parking_candidates
        driver = args[1] if len(args) > 1 else kwargs.get("driver")
        previous_plan_and_drive = driver.plan_and_drive

        def planned_candidate(*_candidate_args, **_candidate_kwargs):
            return [(0.0, forced_spot)]

        def planned_drive(start_xy, goal_xy, goal_yaw=None):
            return previous_plan_and_drive(
                start_xy, goal_xy,
                goal_yaw=(float(forced_yaw) if forced_yaw is not None else goal_yaw))

        frozen_main._parking_candidates = planned_candidate
        driver.plan_and_drive = planned_drive
        try:
            print(f"[execution] 使用任务层已通过同规划器复验的"
                  f"{'放置' if bool(getattr(env, 'holding', False)) else '抓取'}"
                  f"停车位 ({forced_spot[0]:.3f},{forced_spot[1]:.3f})"
                  f"，目标航向={None if forced_yaw is None else round(float(forced_yaw), 3)}")
            result = _frozen_navigate_to(*args, **kwargs)
        finally:
            frozen_main._parking_candidates = previous
            driver.plan_and_drive = previous_plan_and_drive
        if result[1]:
            return result
        print("[execution] 已验证停车位执行未收敛，进入常规恢复候选")

    classification = last_failure()
    use_expanded = bool(
        classification and classification["code"] ==
        "navigation.pick.no_reachable_parking")
    if not use_expanded:
        return _frozen_navigate_to(*args, **kwargs)
    previous = frozen_main._parking_candidates
    frozen_main._parking_candidates = _expanded_parking_candidates
    try:
        print("[recovery] 上次抓取停车搜索失败，本次扩大候选集后重新规划")
        return _frozen_navigate_to(*args, **kwargs)
    finally:
        frozen_main._parking_candidates = previous


def _run_single_v2(*args, **kwargs):
    global _active_mission_plan
    reset_failure_context()
    previous = _active_mission_plan
    mission_plan = kwargs.get("mission_plan")
    _active_mission_plan = mission_plan if isinstance(mission_plan, dict) else None
    try:
        return _frozen_run_single(*args, **kwargs)
    finally:
        _active_mission_plan = previous


def _geometric_search_v2(env, positions, zone, candidates, start_xy,
                         start_yaw, branch=2, first_allowed=None):
    # Keep four distinct terminal parking branches during recovery planning.
    return _frozen_geometric_search(
        env, positions, zone, candidates, start_xy, start_yaw,
        branch=max(4, int(branch)), first_allowed=first_allowed)


def _validate_action_routes(env, args, positions, zone, start_xy, start_yaw,
                            action):
    """Run the same planner family used by execution on both action legs."""
    planner = args.planner
    color = action["color"]
    pick_map = frozen_main.GridMap(mechanics=(
        env.mechanics_profile(
            nominal_speed_mps=0.18, nominal_turn_rate_rps=0.65,
            uncertainty_enabled=planner == "ustable")
        if planner in ("stable", "ustable", "zmp") else None))
    pick_map.add_obstacles([
        (*xy, frozen_main._block_obstacle_radius(xy, zone), name)
        for name, xy in positions.items()
    ])
    pick_spot = tuple(float(v) for v in action["pick_spot"])
    pick_path = pick_map.plan(start_xy, pick_spot, start_yaw, planner=planner)
    if pick_path is None:
        return None, "pick_route_rejected_by_execution_planner"
    pick_path_yaw = frozen_main._path_end_yaw(pick_path, start_yaw)
    pick_goal_yaw = _best_parking_yaw(
        env, pick_spot, positions[color], pick_path_yaw)
    if pick_goal_yaw is None:
        return None, "pick_parking_has_no_robust_goal_yaw"
    if not _parking_pose_robust(
            env, pick_spot, positions[color], pick_goal_yaw, carried=False):
        return None, "pick_parking_not_robust_to_tracking_tolerance"
    if not _final_turn_feasible(pick_map, pick_path_yaw, pick_goal_yaw, planner):
        return None, "pick_goal_yaw_turn_rejected_by_mechanics"
    pick_yaw = pick_goal_yaw

    transport = action["transport"]
    profile_name = action.get("transport_profile")
    base_transport = dict(frozen_main.TRANSPORT_PROFILES.get(
        profile_name, transport))
    payload_profile = env.mechanics_profile(
        payload_color=color,
        payload_offset=(float(base_transport["front_m"]), 0.0,
                        float(base_transport["payload_z_m"])),
        nominal_speed_mps=0.16 * float(base_transport["speed_scale"]),
        nominal_turn_rate_rps=0.65 * float(base_transport["speed_scale"]),
        uncertainty_enabled=planner == "ustable")
    delivery_map = frozen_main.GridMap(mechanics=(
        payload_profile if planner in ("stable", "ustable", "zmp") else None))
    delivery_map.add_obstacles([
        (*xy, frozen_main._block_obstacle_radius(xy, zone), name)
        for name, xy in positions.items() if name != color
    ])
    drop_spot = tuple(float(v) for v in action["drop_spot"])
    delivery_path = delivery_map.plan(
        pick_spot, drop_spot, pick_yaw, planner=planner)
    if delivery_path is None:
        return None, "delivery_route_rejected_by_execution_planner"
    delivery_path_yaw = frozen_main._path_end_yaw(delivery_path, pick_yaw)
    delivery_goal_yaw = _best_parking_yaw(
        env, drop_spot, action["drop_xy"], delivery_path_yaw)
    if delivery_goal_yaw is None:
        return None, "delivery_parking_has_no_robust_goal_yaw"
    if not _parking_pose_robust(
            env, drop_spot, action["drop_xy"], delivery_goal_yaw, carried=True):
        return None, "delivery_parking_not_robust_to_tracking_tolerance"
    if not _final_turn_feasible(
            delivery_map, delivery_path_yaw, delivery_goal_yaw, planner):
        return None, "delivery_goal_yaw_turn_rejected_by_mechanics"
    checked = dict(action)
    # The frozen full-task search stored posture scale × predicted risk scale in
    # one field.  Execution planning then multiplied by another U-B4 risk scale.
    # V2 keeps the verified posture envelope and execution risk scale separate,
    # preventing accidental double slowing while preserving the safety check.
    checked["transport"] = base_transport
    checked["task_predicted_combined_speed_scale"] = float(
        transport["speed_scale"])
    checked["execution_route_check"] = {
        "passed": True,
        "planner": planner,
        "pick_path_m": frozen_main._path_length(pick_path),
        "delivery_path_m": frozen_main._path_length(delivery_path),
        "pick_goal_yaw_rad": float(pick_goal_yaw),
        "delivery_goal_yaw_rad": float(delivery_goal_yaw),
        "pick_risk_speed_scale": float(
            (pick_map.last_plan_info or {}).get("recommended_speed_scale", 1.0)),
        "delivery_risk_speed_scale": float(
            (delivery_map.last_plan_info or {}).get("recommended_speed_scale", 1.0)),
        "transport_posture_speed_scale": float(base_transport["speed_scale"]),
    }
    checked["end_yaw"] = float(delivery_goal_yaw)
    return checked, None


def _best_parking_yaw(env, spot, target_xy, reference_yaw):
    """Choose a chassis yaw that maximizes arm margin at a fixed parking pose."""
    spot = np.asarray(spot, dtype=float)
    target = np.asarray(target_xy, dtype=float)
    chassis_z = float(env.chassis_pose()[0][2])
    pick_z = (frozen_main.BLOCK_TOP - frozen_main.BLOCK_HALF +
              frozen_main.GRASP_CLEARANCE)
    place_z = (frozen_main.PLACE_DISC_TOP + frozen_main.BLOCK_HALF +
               frozen_main.PLACE_RELEASE_CLEARANCE)
    best = None
    for yaw in np.linspace(-np.pi, np.pi, 32, endpoint=False):
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        arm_base = (np.asarray([spot[0], spot[1], chassis_z]) +
                    rotation @ np.asarray(frozen_main.ARM_OFFSET, dtype=float))
        solutions = [FrozenController.ik_for_base(
            [target[0], target[1], z], arm_base, rotation)
            for z in (frozen_main.LIFT_Z, pick_z, place_z)]
        if any(solution is None for solution in solutions):
            continue
        elbow = min(abs(float(np.sin(solution[2]))) for solution in solutions)
        margin = min(
            min(float(solution[index] - frozen_main.ARM_LIMITS[index][0]),
                float(frozen_main.ARM_LIMITS[index][1] - solution[index]))
            for solution in solutions for index in range(4))
        if elbow < 0.60 or margin < np.radians(7.0):
            continue
        turn = abs(float((yaw - reference_yaw + np.pi) % (2.0 * np.pi) - np.pi))
        score = elbow + 0.2 * margin - 0.02 * turn
        if best is None or score > best[0]:
            best = (score, float(yaw))
    return None if best is None else best[1]


def _final_turn_feasible(gmap, path_yaw, goal_yaw, planner):
    if planner not in ("stable", "ustable", "zmp") or gmap.mechanics is None:
        return True
    delta = float((goal_yaw - path_yaw + np.pi) % (2.0 * np.pi) - np.pi)
    if planner == "ustable":
        _, assessment = gmap.mechanics.fastest_feasible_primitive(
            0.0, delta, pivot=True)
    else:
        assessment = gmap.mechanics.assess_primitive(0.0, delta, pivot=True)
    return bool(assessment.feasible)


def _parking_pose_robust(env, spot, target_xy, nominal_yaw, *, carried):
    """Require IK margin across the controller's terminal pose tolerance.

    The task search previously checked only the mathematical parking point and
    nominal path heading.  Stop-go control is intentionally allowed to stop a
    few centimetres away, which can move the arm into a near-straight
    singularity.  This deterministic envelope checks radial/lateral position
    and heading perturbations before an action is called executable.
    """
    spot = np.asarray(spot, dtype=float)
    target = np.asarray(target_xy, dtype=float)
    radial = spot - target
    norm = float(np.linalg.norm(radial))
    if norm < 1e-9:
        return False
    radial /= norm
    lateral = np.asarray([-radial[1], radial[0]], dtype=float)
    position_offsets = (
        np.zeros(2), radial * 0.04, -radial * 0.04,
        lateral * 0.03, -lateral * 0.03,
    )
    yaw_offsets = np.radians((-5.0, 0.0, 5.0))
    chassis_z = float(env.chassis_pose()[0][2])
    pick_z = (frozen_main.BLOCK_TOP - frozen_main.BLOCK_HALF +
              frozen_main.GRASP_CLEARANCE)
    place_z = (frozen_main.PLACE_DISC_TOP + frozen_main.BLOCK_HALF +
               frozen_main.PLACE_RELEASE_CLEARANCE)
    for offset in position_offsets:
        sampled_spot = spot + offset
        for yaw_delta in yaw_offsets:
            yaw = float(nominal_yaw + yaw_delta)
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            arm_base = (np.asarray([sampled_spot[0], sampled_spot[1], chassis_z]) +
                        rotation @ np.asarray(frozen_main.ARM_OFFSET, dtype=float))
            solutions = [FrozenController.ik_for_base(
                [target[0], target[1], z], arm_base, rotation)
                for z in (frozen_main.LIFT_Z, pick_z, place_z)]
            if any(solution is None for solution in solutions):
                return False
            if min(abs(float(np.sin(solution[2])))
                   for solution in solutions) < 0.55:
                return False
            margin = min(
                min(float(solution[index] - frozen_main.ARM_LIMITS[index][0]),
                    float(frozen_main.ARM_LIMITS[index][1] - solution[index]))
                for solution in solutions for index in range(4))
            if margin < np.radians(5.0):
                return False
    return True


def _plan_full_remaining_mission_v2(env, args, positions, zone, candidates,
                                    start_xy, start_yaw):
    """Finite task search with an execution-planner consistency gate."""
    started = time.perf_counter()
    budget_s = max(90.0, float(frozen_main.FULL_PLAN_BUDGET_S))
    deadline = started + budget_s
    states = [{
        "remaining": tuple(sorted(candidates)), "positions": dict(positions),
        "xy": tuple(start_xy), "yaw": float(start_yaw), "cost": 0.0,
        "actions": [],
    }]
    expanded = 0
    rejected = collections.Counter()
    timed_out = False
    while states and states[0]["remaining"]:
        next_states = []
        for state in states:
            for color in state["remaining"]:
                if time.perf_counter() >= deadline:
                    timed_out = True
                    break
                action = _frozen_full_transition(
                    env, args, state["positions"], zone, state["xy"],
                    state["yaw"], color, deadline)
                expanded += 1
                if action is None:
                    rejected["task_transition_infeasible"] += 1
                    continue
                checked, reason = _validate_action_routes(
                    env, args, state["positions"], zone, state["xy"],
                    state["yaw"], action)
                if checked is None:
                    rejected[reason] += 1
                    continue
                new_positions = dict(state["positions"])
                new_positions[color] = tuple(checked["drop_xy"])
                next_states.append({
                    "remaining": tuple(
                        item for item in state["remaining"] if item != color),
                    "positions": new_positions,
                    "xy": tuple(checked["end_xy"]),
                    "yaw": float(checked["end_yaw"]),
                    "cost": float(state["cost"] + checked["cost"]),
                    "actions": state["actions"] + [checked],
                })
            if timed_out:
                break
        if timed_out or not next_states:
            states = next_states
            break
        grouped = {}
        for state in sorted(next_states, key=lambda item: item["cost"]):
            key = (state["remaining"], state["actions"][-1]["color"])
            bucket = grouped.setdefault(key, [])
            if len(bucket) < 3:
                bucket.append(state)
        states = [item for bucket in grouped.values() for item in bucket][:18]
    complete = [state for state in states if not state["remaining"]]
    diagnostics = {
        "complete": bool(complete), "timed_out": timed_out,
        "expanded_transitions": expanded,
        "execution_route_rejections": dict(sorted(rejected.items())),
        "planning_wall_s": float(time.perf_counter() - started),
        "budget_s": budget_s,
        "execution_planner_consistency_gate": True,
    }
    if not complete:
        return None, diagnostics
    best = min(complete, key=lambda item: item["cost"])
    diagnostics.update({
        "predicted_total_cost": float(best["cost"]),
        "predicted_sequence": [action["color"] for action in best["actions"]],
    })
    return best, diagnostics


def _choose_target_v2(env, per, args, done, failed):
    """Replace an unverified geometric fallback by a matched one-step action.

    A complete safe sequence may not exist under the current uncertainty
    boundary even though one safe action can change the scene and make the
    remainder feasible.  The frozen fallback returned a geometric action and
    execution independently chose another parking pose.  V2 first keeps any
    fully checked action; otherwise it performs a rolling one-step search with
    the same transition and execution planner used by the robot.
    """
    target, info = _frozen_choose_target(env, per, args, done, failed)
    selected = info.get("_selected_plan") if info else None
    if (args.task_planner != "full" or
            (selected and selected.get("execution_route_check", {}).get("passed"))):
        return target, info

    colors = ("red", "blue", "yellow")
    candidates = [color for color in colors if color not in done and color not in failed]
    positions = {}
    rgb = None if args.no_render else env.render()
    for color in colors:
        if args.no_render:
            point = env.block_pos(color)
            positions[color] = (float(point[0]), float(point[1]))
        else:
            located = per.locate(rgb, color)
            if located is not None:
                positions[color] = (float(located[0]), float(located[1]))
    available = [color for color in candidates if color in positions]
    chassis, yaw = env.chassis_pose()
    start_xy = (float(chassis[0]), float(chassis[1]))
    zone = (env.place_pos()[:2] if args.no_render else
            np.asarray(per.fixed_zone_xy, dtype=float))
    deadline = time.perf_counter() + 75.0
    checked_actions = []
    rejected = collections.Counter()
    for color in available:
        if time.perf_counter() >= deadline:
            rejected["rolling_recovery_budget_exhausted"] += 1
            break
        action = _frozen_full_transition(
            env, args, positions, zone, start_xy, yaw, color, deadline)
        if action is None:
            rejected["task_transition_infeasible"] += 1
            continue
        checked, reason = _validate_action_routes(
            env, args, positions, zone, start_xy, yaw, action)
        if checked is None:
            rejected[reason] += 1
            continue
        checked_actions.append(checked)
    info = dict(info or {})
    info["_rolling_mechanics_recovery"] = {
        "attempted": True, "available": available,
        "feasible_actions": [action["color"] for action in checked_actions],
        "rejections": dict(sorted(rejected.items())),
    }
    if not checked_actions:
        info.pop("_selected_plan", None)
        print("[recovery] 几何回退没有通过同规划器单步复验，安全停止")
        return None, info
    checked = min(checked_actions, key=lambda action: action["cost"])
    checked["fallback"] = "matched_one_step_mechanics_recovery"
    checked["rolling_mechanics_recovery"] = info["_rolling_mechanics_recovery"]
    info["_selected_plan"] = checked
    print(f"[recovery] 完整序列不可得，选择同规划器验证的单步动作 "
          f"【{checked['color']}】；执行后按实测状态重规划")
    return checked["color"], info


class V2Controller(FrozenController):
    """Record which closed-loop policy caused the next retry."""

    def recover_for_retry(self, target_color, block_top_z):
        classification = last_failure()
        lines = super().recover_for_retry(target_color, block_top_z)
        if classification is None:
            lines.append("[recovery] policy=safe_reset_reobserve_replan")
        else:
            lines.append(
                f"[recovery] trigger={classification['code']} "
                f"policy={classification['recommended_recovery']}")
        return lines


_frozen_write_report = frozen_main.write_report


def _write_report_v2(args, target_color, zone_color, records, elapsed_s,
                     dynamics=None, planning=None):
    failure_summary = annotate_records(records)
    path = _frozen_write_report(
        args, target_color, zone_color, records, elapsed_s,
        dynamics=dynamics, planning=planning)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 6
    report["software_variant"] = "post_freeze_closed_loop_v2"
    protocol_path = (frozen_main.pathlib.Path(__file__).resolve().parent /
                     "output" / "research" / "data" / "sci_v2_protocol.json")
    protocol_hash = (hashlib.sha256(protocol_path.read_bytes()).hexdigest()
                     if protocol_path.exists() else None)
    report["v2_experiment"] = {
        "label": _v2_experiment_label,
        "registered_u_b4_speed_scales": (
            [1.0, 0.85, 0.70, 0.55, 0.40]
            if _v2_speed_scales is None else list(_v2_speed_scales)),
        "speed_policy": "adaptive" if _v2_speed_scales is None else "fixed_registered_set",
        "protocol_sha256": protocol_hash,
        "task_execution_consistency_gate": True,
        "separate_posture_and_risk_speed_scales": True,
    }
    report["feedback_events"] = list(_v2_feedback_events)
    report["summary"]["feedback_event_count"] = len(_v2_feedback_events)
    report["summary"]["feedback_recovery_count"] = sum(
        int(event.get("recovered") is True) for event in _v2_feedback_events)
    report["failure_taxonomy"] = {
        "schema": "failure_taxonomy.py/v1",
        **failure_summary,
    }
    report["summary"]["terminal_failure_counts"] = failure_summary[
        "terminal_failure_counts"]
    report["summary"]["recovery_attempts"] = failure_summary["recovery_attempts"]
    report["summary"]["recovery_successes"] = failure_summary["recovery_successes"]
    report["summary"]["recovery_success_rate"] = failure_summary[
        "recovery_success_rate"]
    report["summary"]["failure_stage_counts"] = dict(collections.Counter(
        trial.get("failure_stage") for trial in records
        if not trial.get("success") and trial.get("failure_stage")))
    planning_recoveries = [
        trial.get("mission_plan") for trial in records
        if isinstance(trial.get("mission_plan"), dict) and
        trial["mission_plan"].get("fallback")
    ]
    report["summary"]["task_planning_recovery_actions"] = len(
        planning_recoveries)
    report["summary"]["task_planning_recovery_successes"] = sum(
        int(bool(trial.get("success") and
                 isinstance(trial.get("mission_plan"), dict) and
                 trial["mission_plan"].get("fallback"))) for trial in records)
    payload = (report.get("dynamics") or {}).get("payload_transport") or {}
    report["summary"]["payload_drop_event_count"] = payload.get(
        "drop_event_count", 0)
    report["summary"]["max_payload_relative_translation_drift_m"] = payload.get(
        "max_relative_translation_drift_m")
    report["summary"]["max_payload_relative_rotation_drift_deg"] = payload.get(
        "max_relative_rotation_drift_deg")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


frozen_main.Controller = V2Controller
frozen_main.SimEnv = V2SimEnv
frozen_main.Perception = V2Perception
frozen_main._failure_reason = structured_failure_reason
frozen_main.write_report = _write_report_v2
frozen_main.navigate_to = _navigate_to_v2
frozen_main._run_single = _run_single_v2
frozen_main._plan_geometric_remaining_mission = _geometric_search_v2
frozen_main._plan_full_remaining_mission = _plan_full_remaining_mission_v2
frozen_main.choose_target = _choose_target_v2


if __name__ == "__main__":
    _configure_v2_cli()
    frozen_main.main()
