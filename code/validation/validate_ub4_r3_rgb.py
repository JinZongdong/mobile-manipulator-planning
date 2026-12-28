"""R3 single-camera provenance/recovery contracts and an explicit RGB probe."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from execution_observation_ub4_7 import BlockObservation, ObservationUnavailable
from observation_ub4_9_r3 import (
    R3ControllerMixin, R3PerceptionMixin, _SingleCameraBlockProxy)


class FakeEnv:
    def __init__(self):
        self.data = SimpleNamespace(time=0., ctrl=np.zeros(5))
        self.ctrl_grip = 4
        self.renderer = object()
        self.holding = False
        self.position = np.asarray([.45, 0., .035])
        self.truth_queries = 0

    def tool_pos(self):
        return self.position.copy()

    def arm_base_world(self):
        return np.asarray([0., 0., .2])

    def block_pos(self, color):
        self.truth_queries += 1
        raise AssertionError("RGB correction must not query object truth")


class FakePerception:
    minimum_control_confidence = .35
    maximum_cached_control_age_s = 20.

    def __init__(self, env, readings):
        self.env = env
        self.readings = list(readings)
        self.control_observations = []

    def observe_block(self, color, purpose):
        item = self.readings.pop(0) if self.readings else None
        value = BlockObservation(color, purpose, "fixed_rgb", self.env.data.time,
            item, 1. if item is not None else 0., item is not None,
            "synthetic visible target" if item is not None else "synthetic occlusion")
        self.control_observations.append(asdict(value))
        return value


class Perception(R3PerceptionMixin, FakePerception):
    pass


class Recovery(R3ControllerMixin):
    def __init__(self, env):
        self.env = env
        self.moves = []
        self.clear = True
        self.move_ok = True
        self.duration = 1.

    def _r3_segment_clear(self, start, finish, target_xy):
        return self.clear

    def move_tool(self, target, **kwargs):
        self.moves.append(list(target))
        self.env.data.time += self.duration
        if self.move_ok:
            self.env.position[:] = target
        return self.move_ok


def contracts():
    checks = {}
    env = FakeEnv()
    per = Perception(env, [(0.45, 0.)])
    fresh = per.observe_block("red", "initial")
    env.data.time = 5.
    cached = per.reuse_observation(fresh, "occluded")
    checks["cached_estimate_keeps_original_measurement_timestamp"] = cached.timestamp_s == 0.
    checks["cached_source_is_not_current_measurement"] = (
        per.control_observations[-1]["is_cached_estimate"] and
        not per.control_observations[-1]["is_current_RGB_measurement"])
    checks["cache_does_not_raise_confidence"] = 0. < cached.confidence < fresh.confidence
    env.data.time = 20.
    checks["unchanged_20s_gate_inclusive"] = per.reuse_observation(fresh, "boundary").valid
    env.data.time = 20.000001
    checks["past_20s_is_rejected"] = not per.reuse_observation(fresh, "stale").valid
    env.data.time = 6.
    checks["cached_estimate_cannot_be_laundered_as_a_fresh_seed"] = not per.reuse_observation(cached, "repeat").valid
    env.data.time = -1.
    checks["future_dated_observation_rejected"] = not per.reuse_observation(fresh, "future").valid

    env = FakeEnv()
    per = Perception(env, [(0.46, .01)])
    controller = Recovery(env)
    restored = controller._r3_reveal_observe_return("red", per)
    checks["reveal_retracts_laterally_not_vertical_only"] = any(
        abs(point[0] - .45) > .10 for point in controller.moves)
    checks["paused_grasp_tool_pose_restored"] = np.allclose(env.position, [.45, 0., .035])
    checks["no_complete_pick_trajectory_replay"] = len(controller.moves) == 4
    checks["new_RGB_target_displacement_retained_for_frozen_servo"] = restored.xy_m == (.46, .01)
    checks["measurement_time_precedes_physical_resume"] = restored.timestamp_s < env.data.time
    checks["recovery_does_not_query_target_truth"] = env.truth_queries == 0

    env = FakeEnv()
    env.data.ctrl[4] = .05
    controller = Recovery(env)
    checks["closed_gripper_disallows_unregistered_payload_withdrawal"] = (
        controller._r3_reveal_observe_return("red", Perception(env, [(.45, 0.)])) is None and
        not controller.moves)
    env.data.ctrl[4] = 0.
    env.holding = True
    checks["marked_payload_disallows_occlusion_withdrawal"] = (
        controller._r3_reveal_observe_return("red", Perception(env, [(.45, 0.)])) is None and
        not controller.moves)

    env = FakeEnv()
    controller = Recovery(env)
    controller.clear = False
    checks["sweep_or_IK_failure_means_no_new_motion"] = (
        controller._r3_reveal_observe_return("red", Perception(env, [(.45, 0.)])) is None and
        not controller.moves)
    missing_map = R3ControllerMixin._r3_segment_clear(
        controller, [.45, 0., .035], [.45, 0., .34], (.45, 0.))
    checks["missing_execution_obstacle_map_fails_closed"] = not missing_map

    env = FakeEnv()
    controller = Recovery(env)
    controller.move_ok = False
    checks["failed_mandatory_withdraw_stops_before_reobserve"] = (
        controller._r3_reveal_observe_return("red", Perception(env, [(.45, 0.)])) is None and
        len(controller.moves) == 1)
    env = FakeEnv()
    controller = Recovery(env)
    controller.duration = 11.
    checks["age_rechecked_after_physical_return"] = (
        controller._r3_reveal_observe_return("red", Perception(env, [(.45, 0.)])) is None and
        any(e["event"] == "return_observation_expired" for e in controller.rgb_recovery_summary()["events"]))

    env = FakeEnv()
    controller = Recovery(env)
    checks["large_target_motion_requests_replan_without_return_descent"] = (
        controller._r3_reveal_observe_return("red", Perception(env, [(.70, 0.)])) is None and
        len(controller.moves) == 2)

    env = FakeEnv()
    controller = Recovery(env)
    per = Perception(env, [None, (.46, 0.), None, (.47, .01)])
    proxy = _SingleCameraBlockProxy(env, per, controller, "red")
    first, second, third = proxy.block_pos("red"), proxy.block_pos("red"), proxy.block_pos("red")
    checks["first_miss_triggers_one_bounded_active_transaction"] = (
        len(controller.moves) == 4 and controller.rgb_recovery_summary()["active_recovery_count"] == 1)
    checks["subsequent_occlusion_uses_original_RGB_estimate"] = np.allclose(first, second)
    checks["new_visible_movement_supersedes_cached_position"] = np.allclose(third[:2], [.47, .01])
    checks["missing_sample_stays_invalid_in_telemetry"] = any(
        not record["valid"] and record["source"] == "fixed_rgb" for record in per.control_observations)
    env.data.time += 21.
    before = len(controller.moves)
    try:
        proxy.block_pos("red")
        expired_failed = False
    except ObservationUnavailable:
        expired_failed = True
    checks["expired_cache_does_not_restart_recovery_or_proceed"] = expired_failed and len(controller.moves) == before
    checks["proxy_never_uses_target_truth"] = env.truth_queries == 0

    # Inject a deliberately malformed producer, so consumer checks cannot be
    # credited solely to the R3 producer sanitizing its own output.
    class RawObserver(Perception):
        def __init__(self, env, value):
            super().__init__(env, [])
            self.value = value

        def observe_block(self, color, purpose):
            return self.value

    good = BlockObservation("red", "fixture", "fixed_rgb", 0., (.45, 0.), 1., True, "fixture")
    malformed = {
        "nan_x": replace(good, xy_m=(float("nan"), 0.)),
        "infinite_y": replace(good, xy_m=(.45, float("inf"))),
        "one_coordinate": replace(good, xy_m=(.45,)),
        "three_coordinates": replace(good, xy_m=(.45, 0., .03)),
        "nested_coordinates": replace(good, xy_m=((.45,), (0.,))),
        "string_coordinates": replace(good, xy_m=("0.45", "0")),
        "complex_coordinates": replace(good, xy_m=(.45 + 0j, 0j)),
        "boolean_coordinates": replace(good, xy_m=(True, False)),
        "wrong_color": replace(good, color="blue"),
        "nan_timestamp": replace(good, timestamp_s=float("nan")),
        "infinite_timestamp": replace(good, timestamp_s=float("inf")),
        "negative_timestamp": replace(good, timestamp_s=-1.),
        "future_timestamp": replace(good, timestamp_s=1.),
        "missing_timestamp": replace(good, timestamp_s=None),
        "string_timestamp": replace(good, timestamp_s="0"),
        "nan_confidence": replace(good, confidence=float("nan")),
        "infinite_confidence": replace(good, confidence=float("inf")),
        "excess_confidence": replace(good, confidence=1.1),
        "negative_confidence": replace(good, confidence=-.1),
        "non_boolean_valid_flag": replace(good, valid="true"),
        "unexpected_source": replace(good, source="sim_truth_degraded_no_render"),
    }
    negative_rows = []
    for label, malformed_value in malformed.items():
        env = FakeEnv()
        controller = Recovery(env)
        raw = RawObserver(env, malformed_value)
        proxy = _SingleCameraBlockProxy(env, raw, controller, "red")
        rejected = False
        try:
            proxy.block_pos("red")
        except ObservationUnavailable:
            rejected = True
        okay = rejected and not controller.moves and env.truth_queries == 0
        checks[f"malformed_fresh_{label}_fails_without_motion"] = okay

        # A missing live image must not let a malformed old estimate through.
        raw.value = replace(good, valid=False, xy_m=None, confidence=0.)
        proxy = _SingleCameraBlockProxy(env, raw, controller, "red")
        object.__setattr__(proxy, "_fresh_fallback", malformed_value)
        rejected_cached = False
        try:
            proxy.block_pos("red")
        except ObservationUnavailable:
            rejected_cached = True
        checks[f"malformed_cached_{label}_fails_without_motion"] = (
            rejected_cached and not controller.moves and env.truth_queries == 0)
        negative_rows.append({"case": label, "fresh_rejected": okay,
            "cached_rejected": checks[f"malformed_cached_{label}_fails_without_motion"]})
    # A malformed *real producer result* is recorded invalid rather than
    # silently rewritten as a fresh valid reading. Nonfinite times become
    # explicit missing provenance, never the current request time.
    class MalformedProducer(FakePerception):
        def observe_block(self, color, purpose):
            value = replace(good, timestamp_s=float("nan"))
            self.control_observations.append(asdict(value))
            return value
    class SanitizingPerception(R3PerceptionMixin, MalformedProducer):
        pass
    sanitizing = SanitizingPerception(FakeEnv(), [])
    sanitized = sanitizing.observe_block("red", "fixture")
    checks["malformed_producer_time_is_missing_not_retimestamped"] = (
        not sanitized.valid and sanitized.timestamp_s is None and sanitized.xy_m is None)
    checks["malformed_producer_record_is_strict_JSON"] = bool(
        json.dumps(sanitizing.control_observations, allow_nan=False))
    return {"scope": "synthetic single-fixed-RGB occlusion/provenance and safety contracts; not a physical success test",
        "safety_gates_changed": False, "camera_configuration_changed": False,
        "checks": checks, "passed": all(checks.values()), "malformed_input_cases": negative_rows}


def probe(report, seed):
    import main_ub4_9_r2 as parent
    import main_ub4_7
    base_perception = parent.frozen_main.Perception

    class ProbePerception(R3PerceptionMixin, base_perception):
        pass

    class ProbeController(R3ControllerMixin, parent.R2Controller):
        pass

    class ProbeDriver(parent.R2KinematicDriver):
        def __init__(self, env, *args, **kwargs):
            super().__init__(env, *args, **kwargs)
            env.r3_execution_map = self.gmap

    parent.frozen_main.Perception = ProbePerception
    parent.frozen_main.Controller = ProbeController
    parent.frozen_main.KinematicDriver = ProbeDriver
    main_ub4_7.U_B4_7Perception = ProbePerception
    writer = parent.frozen_main.write_report

    def annotated(*args, **kwargs):
        path = writer(*args, **kwargs)
        value = json.loads(path.read_text(encoding="utf-8"))
        controller = parent.R2SimEnv.latest_instance.execution_safety_controller
        value["r3_single_camera_development_probe"] = controller.rgb_recovery_summary()
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return path

    parent.frozen_main.write_report = annotated
    sys.argv = [str(Path(__file__)), "--instruction", "move red block to green zone",
        "--random", "--seed", str(seed), "--planner", "ustable", "--tracking", "stopgo",
        "--task-planner", "full", "--carry-mode", "physical", "--operation-hold", "brake",
        "--retries", "1", "--report", str(report)]
    parent.main_v2._configure_v2_cli()
    parent.frozen_main.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probe-report", type=Path)
    parser.add_argument("--seed", type=int, default=71011)
    args = parser.parse_args()
    destination = args.probe_report or args.output
    if destination is not None and destination.exists():
        raise FileExistsError("Preserve existing evidence and use a new output name")
    if args.probe_report:
        probe(args.probe_report, args.seed)
    else:
        result = contracts()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["passed"]:
            raise SystemExit(1)
