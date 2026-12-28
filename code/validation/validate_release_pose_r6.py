"""Pure release-height contracts: no environment, private FK or physics."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from release_pose_r6 import compute_release_pose, verify_release_pose
from payload_geometry_state_r6 import SOURCE


ROOT = Path(__file__).resolve().parent


def run_checks():
    checks = {}
    def check(name, value):
        checks[name] = bool(value)
        if not value:
            raise AssertionError(name)
    def payload(offset=(0., 0., 0.), rotation=None, **kwargs):
        return {"color": "blue", "source": SOURCE, "offset_tool_m": list(offset),
            "rotation_tool": np.eye(3).tolist() if rotation is None else rotation,
            "uncertainty_m": .002, **kwargs}
    def solve(item, **kwargs):
        return compute_release_pose(item, tool_rotation_world=np.eye(3), **kwargs)
    ordinary = solve(payload())
    check("ordinary_upright_preserves_18mm_release_gap_and_2mm_padding", ordinary["passed"] and
          abs(ordinary["tool_z_m"]-.054) < 1e-12 and abs(ordinary["predicted_payload_bottom_z_m"]-.024) < 1e-12)
    shifted = solve(payload(offset=(.01, -.02, -.0135)))
    check("nominal_lower_grasp_offset_is_not_treated_as_tool_centered_cube", shifted["passed"] and
          abs(shifted["tool_z_m"]-.0675) < 1e-12)
    lower_slip = solve(payload(offset=(.01, -.02, -.025)))
    check("downward_relative_slip_raises_release_height_without_changing_drop_xy", abs(
          lower_slip["tool_z_m"]-.079) < 1e-12 and "target_xy" not in lower_slip)
    a = np.pi/4.
    tilt = [[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]]
    tilted = solve(payload(rotation=tilt))
    check("full_3D_cube_tilt_uses_projected_vertical_half_extent", tilted["passed"] and abs(
          tilted["payload_half_extent_world_z_m"]-.03*np.sqrt(2.)) < 1e-12)
    transformed = compute_release_pose(payload(offset=(0., -.02, -.01), rotation=tilt), tool_rotation_world=tilt)
    check("tool_rotation_transforms_both_relative_translation_and_rotation", transformed["passed"] and
          abs(transformed["offset_world_z_m"]-(-.03/np.sqrt(2.))) < 1e-12 and
          abs(transformed["payload_half_extent_world_z_m"]-.03) < 1e-12)
    elevated = solve(payload(offset=(0., 0., .05)))
    check("height_never_falls_below_original_52mm_when_payload_sits_high", elevated["passed"] and
          elevated["tool_z_m"] == .052 and elevated["predicted_payload_bottom_z_m"] > .024)
    conservative = solve(payload(uncertainty_m=.006), support_z_m=.01,
                         release_clearance_m=.02, model_padding_m=.004, minimum_tool_z_m=.06)
    check("stronger_support_clearance_and_descriptor_padding_are_retained", conservative["passed"] and
          abs(conservative["payload_model_padding_m"]-.006) < 1e-12 and
          abs(conservative["predicted_payload_bottom_z_m"]-.036) < 1e-12)
    recorded = payload(offset=(1.289287549781804e-7, -.009651784632989671, -.024145138902874057),
        rotation=[-.9999202083097423, -.012632379563374567, -6.062622969456661e-7, 2.9763728315312945e-8])
    actual = solve(recorded)
    old = verify_release_pose(recorded, tool_rotation_world=np.eye(3), tool_z_m=.052)
    corrected = verify_release_pose(recorded, tool_rotation_world=np.eye(3), tool_z_m=actual["tool_z_m"])
    check("v5_recorded_6D_relative_pose_old52mm_penetration_stays_rejected", not old["passed"] and
          old["predicted_payload_bottom_z_m"] < 0. and actual["tool_z_m"] > .075)
    check("v5_recorded_pose_is_corrected_by_raising_height_not_relabeling_penetration", corrected["passed"] and
          abs(corrected["predicted_payload_bottom_z_m"]-.024) < 1e-12 and
          corrected["release_authorization_granted"] is False)
    # This deliberately uses a synthetic recorded pose; it does not turn the
    # preserved v5 failure into a passing physical trial.
    changed_orientation = verify_release_pose(payload(), tool_rotation_world=tilt, tool_z_m=ordinary["tool_z_m"])
    check("final_IK_rotation_change_requires_recalculation_not_old_height_reuse", not changed_orientation["passed"])
    for field, value in (("minimum_tool_z_m", .051), ("support_z_m", .003),
                          ("release_clearance_m", .017), ("model_padding_m", .001)):
        invalid = solve(payload(), **{field: value})
        check("cannot_lower_original_"+field, not invalid["passed"] and invalid["tool_z_m"] is None)
    for name, item in (
        ("NaN_offset", payload(offset=(0., 0., float("nan")))),
        ("missing_rotation", {key: value for key, value in payload().items() if key != "rotation_tool"}),
        ("zero_quaternion", payload(rotation=[0., 0., 0., 0.])),
        ("NaN_quaternion", payload(rotation=[float("nan"), 0., 0., 0.])),
        ("invalid_rotation", payload(rotation=np.diag([1., 1., -1.]).tolist())),
        ("initial_pose", payload(source="simulation_registered_grasp_relative_telemetry")),
        ("provisional_pose", payload(source="simulation_unregistered_probe_relative_telemetry")),
        ("world_frame_ambiguity", payload(offset_world_m=[0., 0., 0.])),
        ("unregistered_transport", payload(registered_transport=False)),
        ("negative_descriptor_padding", payload(uncertainty_m=-.001)),
        ("unknown_color", payload(color="green"))):
        invalid = solve(item)
        check("invalid_input_fails_closed_"+name, not invalid["passed"] and invalid["tool_z_m"] is None)
    check("mismatched_target_identity_fails_closed", not solve(payload(), expected_color="red")["passed"])
    check("nonfinite_goal_tool_rotation_fails_closed", not compute_release_pose(payload(),
          tool_rotation_world=[[float("inf"), 0., 0.], [0., 1., 0.], [0., 0., 1.]])["passed"])
    check("nonfinite_actual_FK_height_fails_closed", not verify_release_pose(payload(),
          tool_rotation_world=np.eye(3), tool_z_m=float("nan"))["passed"])
    check("boolean_scalar_gate_fails_closed", not solve(payload(), minimum_tool_z_m=True)["passed"])
    item = payload(offset=(.001, -.002, -.014), rotation=tilt)
    before = deepcopy(item)
    first, second = solve(item), solve(item)
    check("helper_is_deterministic_and_never_mutates_descriptor", first == second and item == before)
    check("source_and_prediction_scope_remain_explicit", all(first[key] is expected for key, expected in (
          ("release_authorization_granted", False), ("full_state_sensor_estimated", False),
          ("same_carry_identity_and_freshness_must_be_checked_by_caller", True),
          ("new_IK_FK_and_full_path_clearance_checks_required", True),
          ("future_motion_and_intersample_slip_not_guaranteed", True))) and first["object_world_pose_queries"] == 0)
    return {"schema_version": 1, "role": "pure_release_pose_contract_not_robot_physics",
        "passed": all(checks.values()), "check_count": len(checks), "checks": checks,
        "robot_trials": 0, "physics_steps": 0, "object_world_pose_queries": 0,
        "source_sha256": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                          ("release_pose_r6.py", "validate_release_pose_r6.py")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    target = ROOT / args.output
    if target.exists():
        raise FileExistsError("preserve earlier evidence; use a new output path")
    result = run_checks()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": result["passed"], "checks": result["check_count"], "output": str(target)}))


if __name__ == "__main__":
    main()
