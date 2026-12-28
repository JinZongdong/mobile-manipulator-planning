"""Recorded stopped-pose private FK -> production release request contract.

No SimEnv is constructed, no physics step is taken and no live state is
written. The bounded fixture contains robot proprioception and the already
recorded relative-payload measurement, not object world XY control inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

import main_ub4_9_r6 as entry
from manipulation_geometry_r6 import ManipulatorGeometry
from manipulation_guard_r6 import validated_place_request, resolved_placement_target


ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "output/research/ub4_r6/fixtures/release_pose_v5_fk_fixture.json"
FIXTURE_SHA256 = "16a098d1b35ca41fa427ba0a9eca4fc8be321d23e2acae6ef7fee5fa3cd5b515"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    scene = ROOT / "scene.xml"
    if (hashlib.sha256(FIXTURE.read_bytes()).hexdigest() != FIXTURE_SHA256
            or hashlib.sha256(scene.read_bytes()).hexdigest() != fixture["scene_xml_sha256"]):
        raise ValueError("Recorded FK fixture or model bytes changed")
    model = mujoco.MjModel.from_xml_string(scene.read_text(encoding="utf-8"))
    geometry = ManipulatorGeometry(model)
    proprioception = fixture["proprioception"]
    payload = fixture["payload"]
    position = np.asarray(proprioception["chassis_position_m"], dtype=float)
    w, x, y, z = proprioception["chassis_quaternion_wxyz"]
    yaw = math.atan2(2. * (w*z + x*y), 1. - 2. * (y*y + z*z))
    env = SimpleNamespace(holding=True, _carry=(payload["color"],),
        data=SimpleNamespace(time=fixture["time_s"],
        qpos=np.asarray(proprioception["gripper_qpos"], dtype=float).copy()),
        gripper_qpos_idx=[0, 1], chassis_pose=lambda: (position.copy(), yaw))
    controller = object.__new__(entry.R6Controller)
    controller.env = env
    controller._r6_geometry = lambda: geometry
    controller._r6_geometry_arguments = lambda: {"proprioception": proprioception,
                                                   "held_payload": payload}
    before = env.data.qpos.copy()
    request = controller._r6_resolve_release_request(fixture["place_xy_m"], payload["color"])
    controller._r6_operation = "place"
    controller._r6_target_color = payload["color"]
    controller._r6_place_request = request
    accepted = validated_place_request(controller, place_xy=fixture["place_xy_m"])
    original = [*fixture["place_xy_m"], request["original_z_m"]]
    mapped = resolved_placement_target(controller, original)
    controller._r6_operation = None
    outside = resolved_placement_target(controller, original)
    checks = {
        "recorded_fixture_and_scene_bytes": True,
        "old_failed_task_is_not_relabelled": fixture["role"] == "recorded_stopped_robot_private_FK_fixture_not_task_or_physics_success",
        "current_recorded_relative_pose_matches_color": request["color"] == payload["color"],
        "new_private_FK_height_is_above_original": request["resolved_z_m"] > .052,
        "final_FK_height_proof_validates_in_production_guard": accepted is request,
        "final_FK_bottom_preserves_release_clearance_and_padding":
            request["goal_FK_payload_bottom_z_m"] >= request["release_geometry"]["required_payload_bottom_z_m"],
        "height_resolution_is_bounded": 1 <= request["height_resolution_iterations"] <= 6,
        "same_requested_drop_xy": request["place_xy_m"] == fixture["place_xy_m"],
        "actual_command_uses_verified_tool_XY_and_height": np.allclose(mapped,
            [*request["resolved_tool_xy_m"], request["resolved_z_m"]], rtol=0., atol=1e-12),
        "FK_payload_center_matches_original_object_drop": np.allclose(
            request["goal_FK_payload_center_xy_m"], fixture["place_xy_m"], rtol=0., atol=1e-6),
        "center_geometry_verification_preserves_same_object_goal":
            request["release_center_geometry"].get("passed") is True and
            request["release_center_geometry"].get("same_object_target_preserved") is True,
        "reference_does_not_leak_outside_placement": np.array_equal(outside, original),
        "proprioception_fixture_unchanged": np.array_equal(env.data.qpos, before),
        "pure_calculation_does_not_authorize_release": request["release_geometry"]["release_authorization_granted"] is False,
    }
    report = {"passed": all(checks.values()), "checks": checks,
        "role": "recorded_stopped_pose_production_private_FK_integration_not_task_or_physics_success",
        "fixture_sha256": FIXTURE_SHA256, "reference_failed_task_raw_sha256": fixture["source_raw_sha256"],
        "release_request": request,
        "nominal_to_verified_FK_reference_difference_m": abs(
            request["resolved_z_m"] - request["release_geometry"]["verified_tool_z_m"]),
        "robot_environment_constructed": False, "physics_steps_executed": 0,
        "live_policy_state_write_used": False,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
            (Path(__file__).name, "main_ub4_9_r6.py", "manipulation_geometry_r6.py", "release_pose_r6.py",
             "release_center_r6.py", "manipulation_guard_r6.py", "arm_tracking_r6.py", "scene.xml")}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "check_count": len(checks),
        "height_m": request["resolved_z_m"], "FK_reference_difference_m": report["nominal_to_verified_FK_reference_difference_m"]}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
