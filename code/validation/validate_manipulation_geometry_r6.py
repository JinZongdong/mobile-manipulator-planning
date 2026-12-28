"""Static FK/geometry contracts for R6. No Env, mj_step or robot trial."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from control import Controller
import manipulation_geometry_r6 as geometry


ROOT = Path(__file__).resolve().parent


def run_checks():
    model = mujoco.MjModel.from_xml_string((ROOT / "scene.xml").read_text(encoding="utf-8"))
    primary = mujoco.MjData(model)
    fk = geometry.ManipulatorGeometry(model)
    proprio = {"chassis_position_m": [0., 0., 0.], "chassis_quaternion_wxyz": [1., 0., 0., 0.],
               "arm_qpos": [0., -.2, 1., -.8], "gripper_qpos": [0., 0.]}
    checks = {}
    def check(name, value):
        checks[name] = bool(value)
        if not value:
            raise AssertionError(name)
    def ik(z, x=.4, y=0.):
        q = Controller.ik_for_base([x, y, z], [0., 0., .29], np.eye(3))
        if q is None:
            raise AssertionError("fixture IK unavailable")
        return q
    def inspect(q, objects=None, **kwargs):
        return fk.inspect(q, [0., 0.], proprioception=proprio,
            observed_obstacles={} if objects is None else objects, **kwargs)
    def content_hash():
        arrays = [primary.qpos, primary.qvel, primary.ctrl, primary.xpos, primary.geom_xpos,
                  model.body_pos, model.geom_pos, model.geom_size, model.geom_contype,
                  model.geom_conaffinity, model.pair_friction, model.eq_data]
        return hashlib.sha256(b"".join(np.asarray(array).tobytes() for array in arrays)).hexdigest()
    before = content_hash()
    q = ik(geometry.GRASP_TOOL_Z)
    check("43_5mm_grasp_and_original_52mm_release_constants", geometry.GRASP_TOOL_Z == .0435 and abs(geometry.PLACE_TOOL_Z-.052) < 1e-12)
    pose = fk.tool_pose(proprioception=proprio, q=q)
    check("actual_MJCF_FK_agrees_with_existing_IK", np.allclose(pose["position_m"], [.4, 0., .0435], atol=1e-10))
    nominal = inspect(q, {"red": [.4, 0.]}, allowed_target="red")
    check("full_open_nominal_grasp_has_13_5mm_pad_floor_gap", nominal["passed"] and abs(nominal["floor_gap_m"]-.0135) < 1e-10)
    low = inspect(ik(.034), {"red": [.4, 0.]}, allowed_target="red")
    check("old_34mm_grasp_rejected_by_new_hand_floor_geometry", not low["passed"] and
          any(row["pair"]["obstacle"] == "floor" for row in low["violations"]))
    check("runtime_floor_warning_is_explicit_and_separate", inspect(ik(.040), floor_clearance_m=.002)["passed"] and
          not inspect(ik(.040), floor_clearance_m=.012)["passed"])
    old_close_neighbor = inspect(ik(.052), {"red": [.4, 0.], "blue": [.47, 0.]}, allowed_target="red")
    check("non_target_within_80mm_is_never_proximity_exempt", not old_close_neighbor["passed"] and
          any(row["pair"]["obstacle"] == "block_blue_g" for row in old_close_neighbor["violations"]))
    supplied_spacing = inspect(ik(.052), {"red": [.4, 0.], "blue": [.4889003, -.0220921]}, allowed_target="red")
    check("91_6mm_example_full_open_pad_overlap_is_detected_at_known_yaw", not supplied_spacing["passed"] and
          any(row["pair"]["moving_geom"] == "finger_right_pad_g" and row["pair"]["obstacle"] == "block_blue_g"
              for row in supplied_spacing["violations"]))
    target_high = inspect(ik(.052), {"red": {"xy_m": [.4, 0.], "center_z_m": .1}}, allowed_target="red")
    check("explicit_target_never_exempts_palm_or_wrist", not target_high["passed"] and
          any(row["pair"]["moving_geom"] in ("palm_g", "wrist_g", "wrist_joint_g") and
              row["pair"]["obstacle"] == "block_red_g" for row in target_high["violations"]))
    yaw = np.pi / 4.
    yaw45 = [[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]]
    rotated_target = {"red": {"xy_m": [.4, 0.], "rotation_world": yaw45}}
    closing = fk.check_path([q, q], [[0., 0.], [.025, .025]], proprioception=proprio,
        observed_obstacles=rotated_target, allowed_target="red", commanded_target_pad_contact=True)
    check("yaw45_target_closure_command_is_not_a_fake_full_travel_penetration_failure", closing["passed"])
    closing_neighbor = fk.check_path([q, q], [[0., 0.], [.025, .025]], proprioception=proprio,
        observed_obstacles={**rotated_target, "blue": [.47, 0.]}, allowed_target="red", commanded_target_pad_contact=True)
    check("closure_contact_authorization_never_exempts_a_neighbor", not closing_neighbor["passed"])
    palm_commanded = fk.inspect(ik(.052), [0., 0.], proprioception=proprio, observed_obstacles={
        "red": {"xy_m": [.4, 0.], "center_z_m": .1}}, allowed_target="red", commanded_target_pad_contact=True)
    check("closure_contact_authorization_never_exempts_target_palm_collision", not palm_commanded["passed"] and
          any(row["pair"]["moving_geom"] == "palm_g" for row in palm_commanded["violations"]))
    far = {"blue": {"xy_m": [.534, 0.], "uncertainty_m": 0.}}
    uncertain = {"blue": {"xy_m": [.534, 0.], "uncertainty_m": .012}}
    check("explicit_RGB_error_bound_inflates_non_target_clearance", inspect(ik(.052), far)["passed"] and
          not inspect(ik(.052), uncertain)["passed"])
    check("unmeasured_cube_yaw_is_conservatively_enclosed", not inspect(ik(.052), {"blue": [.52, 0.]})["passed"] and
          inspect(ik(.052), {"blue": {"xy_m": [.52, 0.], "rotation_world": np.eye(3).tolist()}})["passed"])
    # Every corner at every upright yaw stays within the exact all-yaw
    # cylinder. Check its analytic support against many non-axis directions.
    rng = np.random.default_rng(490106)
    unit_axes = np.vstack((np.eye(3), rng.normal(size=(96, 3))))
    unit_axes /= np.linalg.norm(unit_axes, axis=1)[:, None]
    yaws = np.linspace(-np.pi, np.pi, 721)
    cylinder_support = (np.sqrt(2.)*geometry.BLOCK_HALF*np.linalg.norm(unit_axes[:, :2], axis=1)
                        + geometry.BLOCK_HALF*np.abs(unit_axes[:, 2]))
    yaw_support = []
    for angle in yaws:
        matrix = np.asarray([[np.cos(angle), -np.sin(angle), 0.],
                             [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        yaw_support.append(geometry.BLOCK_HALF*np.abs(unit_axes @ matrix).sum(axis=1))
    check("upright_all_yaw_cylinder_analytically_encloses_every_cube_support", np.all(
          np.asarray(yaw_support) <= cylinder_support + 1e-14))
    check("all_yaw_horizontal_radius_is_exact_not_a_reduced_safety_margin", abs(
          np.max(np.asarray(yaw_support)[:, 0])-np.sqrt(2.)*geometry.BLOCK_HALF) < 1e-12)
    shape_bound = geometry._upright_cube_yaw_separation_lower_bound
    sphere_kind = int(mujoco.mjtGeom.mjGEOM_SPHERE)
    capsule_kind = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    box_kind = int(mujoco.mjtGeom.mjGEOM_BOX)
    center = np.zeros(3)
    check("centered_sphere_signed_bound_does_not_use_false_minus_radius_penetration", abs(
          shape_bound(center, np.eye(3), [.01, 0., 0.], sphere_kind, center) + .04) < 1e-12)
    check("capsule_support_uses_center_line_half_length", abs(shape_bound(
          [0., 0., .1], np.eye(3), [.01, .02, 0.], capsule_kind, center)-.04) < 1e-12)
    check("sphere_support_preserves_exact_vertical_separation", abs(shape_bound(
          [0., 0., .1], np.eye(3), [.01, 0., 0.], sphere_kind, center)-.06) < 1e-12)
    q45 = q.copy()
    q45[0] = yaw
    target45 = [.4*np.cos(yaw), .4*np.sin(yaw)]
    opening45 = inspect(q45, {"red": target45}, allowed_target="red")
    open_pad_pairs = [row for row in opening45["pairs"] if
        row["pair"]["moving_geom"] in geometry.PAD_GEOMS and row["pair"]["obstacle"] == "block_red_g"]
    check("rotated_106mm_opening_encloses_unknown_yaw_cube_without_world_AABB_false_overlap", opening45["passed"] and
          len(open_pad_pairs) == 2 and all(row["gap_m"] > .010 for row in open_pad_pairs))
    pad = fk.hand["finger_left_pad_g"]
    old_aabb_gap = geometry._obb_separation_lower_bound(fk.data.geom_xpos[pad],
        fk.data.geom_xmat[pad].reshape(3, 3), model.geom_size[pad], [*target45, geometry.BLOCK_HALF],
        np.eye(3), [np.sqrt(2.)*geometry.BLOCK_HALF, np.sqrt(2.)*geometry.BLOCK_HALF, geometry.BLOCK_HALF])
    check("regression_fixture_exposes_the_old_rotated_world_box_false_rejection", old_aabb_gap < -.004)
    check("unknown_yaw_policy_is_explicit_and_available_for_cache_identity", opening45[
          "unknown_upright_cube_yaw_envelope_policy"] == geometry.UNKNOWN_UPRIGHT_CUBE_YAW_ENVELOPE_POLICY)
    adjacent45 = np.asarray(target45) + .07*np.asarray([np.cos(yaw), np.sin(yaw)])
    crowded45 = inspect(q45, {"red": target45, "blue": adjacent45.tolist()}, allowed_target="red")
    check("tighter_unknown_yaw_bound_still_rejects_actual_neighbor_collision", not crowded45["passed"] and any(
          row["pair"]["obstacle"] == "block_blue_g" for row in crowded45["violations"]))
    closed45 = fk.inspect(q45, [.025, .025], proprioception=proprio,
        observed_obstacles={"red": target45}, allowed_target="red")
    check("tighter_unknown_yaw_bound_still_rejects_uncommanded_target_pad_penetration", not closed45["passed"] and any(
          row["pair"]["obstacle"] == "block_red_g" and row["pair"]["moving_geom"] in geometry.PAD_GEOMS
          for row in closed45["violations"]))
    for shape_kind, half in ((sphere_kind, [.01, 0., 0.]), (capsule_kind, [.01, .02, 0.]),
                             (box_kind, [.01, .015, .02])):
        value = shape_bound([.1, .02, .04], np.asarray(yaw45), half, shape_kind, center)
        translated = shape_bound([3.1, -3.98, 2.04], np.asarray(yaw45), half, shape_kind, [3., -4., 2.])
        check("unknown_yaw_projection_bound_is_translation_invariant_" + str(shape_kind), abs(value-translated) < 1e-12)
    check("malformed_orientation_known_flag_fails_closed", not inspect(ik(.052), {
        "blue": {"xy_m": [.52, 0.], "orientation_known": "false"}})["passed"])
    tilted = q.copy()
    tilted[3] += .3
    tilted_pose = fk.tool_pose(proprioception=proprio, q=tilted)
    check("FK_includes_j3_wrist_orientation", not np.allclose(tilted_pose["rotation_world"], pose["rotation_world"]))
    yawed = fk.tool_pose(proprioception=proprio, q=q, base_xy=[.1, -.2], base_yaw=.7)
    expected = np.asarray([.1 + .4*np.cos(.7), -.2 + .4*np.sin(.7), .0435])
    check("FK_includes_candidate_chassis_translation_and_yaw", np.allclose(yawed["position_m"], expected, atol=1e-10))
    tilted_base = dict(proprio, chassis_quaternion_wxyz=[np.cos(.05), np.sin(.05), 0., 0.])
    roll_pose = fk.tool_pose(proprioception=tilted_base, q=q, base_yaw=.7)
    check("planned_yaw_preserves_measured_base_roll", not np.allclose(roll_pose["rotation_world"], yawed["rotation_world"]))
    check("unknown_obstacle_identity_fails_closed", not inspect(q, {"unknown": [.4, .1]})["passed"])
    check("malformed_or_nonfinite_input_fails_closed", not inspect([0., 0., float('nan'), 0.])["passed"])
    check("missing_explicit_payload_orientation_fails_closed", not inspect(ik(.2), held_payload={"color": "red",
        "offset_tool_m": [0., 0., -.014], "source": "nominal"})["passed"])
    payload = {"color": "red", "offset_tool_m": [0., 0., -.014], "rotation_tool": np.eye(3).tolist(),
               "source": "planned_nominal_pose_not_object_world_truth", "uncertainty_m": 0.}
    placed_payload = inspect(ik(.052), held_payload=payload, payload_floor_clearance_m=0.)
    check("held_cube_floor_checked_at_8mm_release_gap", placed_payload["passed"] and
          any(row["category"] == "payload_floor" and abs(row["gap_m"]-.008) < 1e-10 for row in placed_payload["pairs"]))
    penetrating_payload = inspect(ik(.035), held_payload=payload, payload_floor_clearance_m=0.)
    check("held_payload_floor_penetration_is_never_ignored", not penetrating_payload["passed"] and
          any(row["category"] == "payload_floor" for row in penetrating_payload["violations"]))
    payload_near_blue = inspect(ik(.2), {"blue": {"xy_m": [.45, 0.], "center_z_m": .186}}, held_payload=payload)
    check("held_payload_vs_non_target_collision_detected", not payload_near_blue["passed"] and
          any(row["category"] == "payload_non_target" for row in payload_near_blue["violations"]))
    qa, qb = ik(.2), ik(.2)
    qa[0], qb[0] = -.3, .3
    elevated_neighbor = {"blue": {"xy_m": [.461, 0.], "center_z_m": .2}}
    endpoints = [inspect(value, elevated_neighbor) for value in (qa, qb)]
    swept = fk.check_path([qa, qb], [[0., 0.], [0., 0.]], proprioception=proprio,
                         observed_obstacles=elevated_neighbor)
    check("intermediate_collision_rejected_even_when_endpoints_clear", all(row["passed"] for row in endpoints) and not swept["passed"])
    safe_path = fk.check_path([ik(.12), ik(.24)], proprioception=proprio, observed_obstacles={})
    check("ordinary_safe_polyline_gets_interval_motion_certificate", safe_path["passed"] and safe_path["continuous_free_space_certified"])
    budget = fk.check_path([ik(.044), ik(.34)], proprioception=proprio, observed_obstacles={}, max_samples=2)
    check("subdivision_budget_exhaustion_fails_closed", not budget["passed"] and "budget" in budget.get("detail", ""))
    first = inspect(ik(.028), floor_clearance_m=.002)
    escape_pairs = [row["pair"] for row in first["violations"]]
    escape = fk.check_path([ik(.028), ik(.12)], proprioception=proprio, observed_obstacles={},
                          floor_clearance_m=.002, escape_pairs=escape_pairs)
    check("explicit_initial_contact_can_only_get_sampled_escape_certificate", escape["passed"] and
          not escape["continuous_free_space_certified"] and escape["escape_certificate"]["sampled_only"])
    worse = fk.check_path([ik(.028), ik(.022), ik(.12)], proprioception=proprio, observed_obstacles={},
                         floor_clearance_m=.002, escape_pairs=escape_pairs)
    check("escape_increasing_penetration_is_rejected", not worse["passed"])
    not_clear = fk.check_path([ik(.028), ik(.029)], proprioception=proprio, observed_obstacles={},
                             floor_clearance_m=.002, escape_pairs=escape_pairs)
    check("escape_without_final_required_clearance_is_rejected", not not_clear["passed"])
    soft = dict(proprio, arm_qpos=ik(.12).tolist(), gripper_qpos=[-.001, -.0003])
    measured = fk.inspect(proprioception=soft, observed_obstacles={})
    check("measured_softlimit_state_is_evaluated_without_clamping", measured["passed"] and
          len(measured["measured_soft_limit_deviations"]) == 2 and
          abs(fk.data.qpos[fk.grip_adr[0]] + .001) < 1e-12)
    soft_depart = fk.check_path([ik(.12), ik(.2)], [[-.001, -.0003], [0., 0.]],
        proprioception=soft, observed_obstacles={})
    check("measured_softlimit_departure_toward_valid_range_is_allowed", soft_depart["passed"])
    bad_plan = fk.check_path([ik(.12), ik(.2)], [[-.001, -.0003], [-.002, 0.]],
        proprioception=soft, observed_obstacles={})
    check("new_softlimit_violation_is_never_authorized_by_measured_state", not bad_plan["passed"])
    fake_env = SimpleNamespace(model=model, data=primary)
    fake_env.block_pos = lambda *_: (_ for _ in ()).throw(AssertionError("object truth read"))
    robot_snapshot = geometry.snapshot_proprioception(fake_env)
    check("proprioception_snapshot_does_not_need_object_truth", robot_snapshot["source"].startswith("robot_joint_proprioception"))
    class RobotOnlyQpos:
        def __getitem__(self, index):
            indices = np.arange(model.nq)[index]
            allowed = set(range(fk.chassis_adr, fk.chassis_adr+7)) | set(fk.arm_adr) | set(fk.grip_adr)
            if any(int(value) not in allowed for value in np.atleast_1d(indices)):
                raise AssertionError("object qpos was read")
            return primary.qpos[index]
    guarded = SimpleNamespace(model=model, data=SimpleNamespace(qpos=RobotOnlyQpos()))
    geometry.snapshot_proprioception(guarded)
    check("snapshot_cannot_read_even_one_object_joint_coordinate", True)
    pick = geometry.evaluate_manipulation(fake_env, base_xy=[0., 0.], base_yaw=0., target_xy=[.4, 0.],
        stage="pick", obstacles={"red": [.4, 0.]}, target_color="red", geometry=fk)
    check("nominal_full_hand_pick_preflight_passes", pick["passed"])
    check("planned_payload_retains_same_2mm_padding_as_runtime", pick["payload_padding_m"] == .002 and
          pick["payload_padding_kind"] == "retained_model_clearance_padding_not_a_calibrated_slip_or_noise_bound")
    place = geometry.evaluate_manipulation(fake_env, base_xy=[0., 0.], base_yaw=0., target_xy=[.4, 0.],
        stage="place", obstacles={"red": [-.4, -.4]}, target_color="red", geometry=fk)
    check("nominal_place_descent_open_lift_preflight_passes", place["passed"])
    crowded = geometry.evaluate_manipulation(fake_env, base_xy=[0., 0.], base_yaw=0., target_xy=[.4, 0.],
        stage="place", obstacles={"red": [-.4, -.4], "blue": [.4889003, -.0220921]}, target_color="red", geometry=fk)
    check("crowded_place_is_rejected_before_low_opening", not crowded["passed"])
    raised_neighbor = {"blue": {"xy_m": [.503, 0.], "center_z_m": .15,
                                "rotation_world": np.eye(3).tolist()}}
    descent_qs = [ik(z) for z in np.linspace(.24, .052, 21)]
    narrow = fk.check_path(descent_qs, [[.025, .025]] * len(descent_qs), proprioception=proprio,
        observed_obstacles=raised_neighbor, held_payload=payload, payload_floor_clearance_m=0.)
    wide = fk.check_path(descent_qs, [[.005, .005]] * len(descent_qs), proprioception=proprio,
        observed_obstacles=raised_neighbor, held_payload=payload, payload_floor_clearance_m=0.)
    check("narrow_nominal_jaw_can_miss_a_wider_measured_descent", narrow["passed"] and not wide["passed"])
    union = fk.check_path(descent_qs, [[.0125, .0125]] * len(descent_qs), proprioception=proprio,
        observed_obstacles=raised_neighbor, held_payload=payload, payload_floor_clearance_m=0.,
        gripper_range=[[0., .025], [0., .025]])
    check("whole_physical_jaw_union_rejects_that_planning_false_allow", not union["passed"])
    runtime_place = geometry.evaluate_manipulation(fake_env, base_xy=[0., 0.], base_yaw=0., target_xy=[.4, 0.],
        stage="place", obstacles=raised_neighbor, target_color="red", geometry=fk,
        gripper_qpos=[.005, .005], held_payload=payload)
    check("runtime_high_level_API_uses_explicit_measured_jaw_and_payload", not runtime_place["passed"])
    actual_clear_place = geometry.evaluate_manipulation(fake_env, base_xy=[0., 0.], base_yaw=0., target_xy=[.4, 0.],
        stage="place", obstacles={}, target_color="red", geometry=fk, gripper_qpos=[.012, .013], held_payload=payload)
    check("explicit_actual_jaw_and_registered_payload_can_pass_clear_place", actual_clear_place["passed"] and
          actual_clear_place["jaw_source"] == "explicit_measured_jaw" and actual_clear_place["payload_source"] == payload["source"])
    tight_payload = {"color": "red", "offset_tool_m": [0., 0., -.0135], "rotation_tool": np.eye(3).tolist(),
        "uncertainty_m": .002, "source": "explicit_fixed_relative_pose_prediction"}
    long_start, long_end = ik(.24), ik(.24)
    long_start[0], long_end[0] = -1.4, 1.4
    away = {"base_xy": [-1.5, -1.5], "base_yaw": 0., "proprioception": proprio,
            "observed_obstacles": {}, "held_payload": tight_payload}
    long_path = fk.check_path([long_start, long_end], [[0., 0.], [0., 0.]], **away)
    check("tight_but_clear_rigid_payload_self_pairs_certify_with_original_1025_budget", long_path["passed"] and
          long_path["sample_count"] <= long_path["max_samples"] == 1025 and
          len(long_path["pair_specific_zero_motion_groups"]) == 3)
    check("zero_motion_groups_are_only_same_model_site_body", all(row["body_id"] == int(model.site_bodyid[fk.site]) and
          row["pair"]["obstacle"] in ("wrist_joint_g", "wrist_g", "palm_g")
          for row in long_path["pair_specific_zero_motion_groups"]))
    tight_inspect = fk.inspect(long_start, [0., 0.], **away)
    check("tight_self_distance_still_subtracts_2mm_padding_and_checks_12mm", any(
          row["category"] == "payload_palm_wrist" and 0. <= row["slack_m"] < .001
          and row["required_clearance_m"] == .012 for row in tight_inspect["pairs"]))
    too_close = {**tight_payload, "offset_tool_m": [0., 0., -.0125]}
    bad_rigid = fk.check_path([long_start, long_end], [[0., 0.], [0., 0.]], **{**away, "held_payload": too_close})
    check("same_body_invariant_does_not_bypass_an_actual_self_clearance_violation", not bad_rigid["passed"] and
          any(row["category"] == "payload_palm_wrist" for row in bad_rigid["violations"]))
    world_payload = {key: value for key, value in tight_payload.items() if key != "offset_tool_m"}
    world_payload["offset_world_m"] = [0., 0., -.0135]
    world_inspect = fk.inspect(long_start, [0., 0.], **{**away, "held_payload": world_payload})
    check("world_offset_does_not_receive_a_same_body_zero_bound", all(
          row["predicted_motion_bound_kind"] == "global_reach_bound" for row in world_inspect["pairs"]
          if row["category"] == "payload_palm_wrist"))
    world_path = fk.check_path([long_start, long_end], [[0., 0.], [0., 0.]],
        **{**away, "held_payload": world_payload}, max_samples=128)
    check("world_pose_path_retains_global_subdivision_instead_of_zero_motion_shortcut", not world_path["passed"] and
          "budget" in world_path.get("detail", ""))
    world_rotation = {key: value for key, value in tight_payload.items() if key != "rotation_tool"}
    world_rotation["rotation_world"] = np.eye(3).tolist()
    rotation_inspect = fk.inspect(long_start, [0., 0.], **{**away, "held_payload": world_rotation})
    check("world_rotation_does_not_receive_a_same_body_zero_bound", all(
          row["predicted_motion_bound_kind"] == "global_reach_bound" for row in rotation_inspect["pairs"]
          if row["category"] == "payload_palm_wrist"))
    mixed = {**tight_payload, "offset_world_m": [0., 0., -.0135]}
    mixed_inspect = fk.inspect(long_start, [0., 0.], **{**away, "held_payload": mixed})
    check("ambiguous_tool_and_world_fields_disable_zero_bound", all(
          row["predicted_motion_bound_kind"] == "global_reach_bound" for row in mixed_inspect["pairs"]
          if row["category"] == "payload_palm_wrist"))
    invalid_relative = {**tight_payload, "rotation_tool": [[1., 0., 0.], [0., 2., 0.], [0., 0., 1.]]}
    invalid_inspect = fk.inspect(long_start, [0., 0.], **{**away, "held_payload": invalid_relative})
    check("invalid_tool_pose_cannot_enable_the_rigid_motion_bound", not invalid_inspect["passed"] and
          invalid_inspect["reason"] == "invalid_geometry_input")
    check("payload_floor_and_chassis_keep_global_motion_bound", all(
          row["predicted_motion_bound_kind"] == "global_reach_bound" for row in tight_inspect["pairs"]
          if row["category"] in ("payload_floor", "payload_environment", "payload_non_target")))
    mid_start, mid_end = ik(.24), ik(.24)
    mid_start[0], mid_end[0] = -.5, .5
    between = {"blue": {"xy_m": [-1.1, -1.445], "center_z_m": .2265, "rotation_world": np.eye(3).tolist()}}
    endpoints_clear = [fk.inspect(q, [0., 0.], **{**away, "observed_obstacles": between}) for q in (mid_start, mid_end)]
    middle_bad = fk.check_path([mid_start, mid_end], [[0., 0.], [0., 0.]], **{**away, "observed_obstacles": between})
    check("rigid_self_optimization_still_rejects_a_foreign_obstacle_at_path_midpoint", all(row["passed"] for row in endpoints_clear) and
          not middle_bad["passed"] and any(row["category"] == "payload_non_target" for row in middle_bad["violations"]))
    from payload_geometry_state_r6 import provisional_payload_descriptor, PROVISIONAL_FEEDBACK_SOURCE
    pick_token = {"original_z_m": .034, "resolved_z_m": .0435}
    feedback = {"color": "red", "timestamp_s": 1., "relative_pos": [.009732, 0., -.0155385],
        "relative_quat": [np.cos(.35), 0., 0., np.sin(.35)],
        "contacts": ["finger_left_pad_g", "finger_right_pad_g"], "touch": {"left": .773, "right": .826},
        "floor_contact": False, "grip_z_m": .08, "block_z_m": .0644615,
        "source": PROVISIONAL_FEEDBACK_SOURCE, "additional_object_queries": 0}
    temporary = provisional_payload_descriptor(feedback, expected_color="red", observation_pick_token=pick_token,
        expected_pick_token=pick_token, now=1.)
    lower_qs = [ik(z) for z in np.linspace(.08, .0585385, 17)]
    temporary_arguments = {"proprioception": proprio, "observed_obstacles": {"red": [.4, 0.], "blue": [.8, .8]},
        "held_payload": temporary, "floor_clearance_m": .002}
    lower = fk.check_path(lower_qs, [[.012, .013]] * len(lower_qs), **temporary_arguments)
    final_temporary = fk.inspect(lower_qs[-1], [.012, .013], **temporary_arguments)
    check("temporary_failed_probe_box_deduplicates_only_its_explicit_original_target", lower["passed"] and final_temporary["passed"] and
          not any(row["pair"]["obstacle"] == "block_red_g" for row in final_temporary["pairs"]) and
          any(row["pair"]["obstacle"] == "block_blue_g" for row in final_temporary["pairs"]) and
          temporary["registered_transport"] is False and temporary["grasp_verification_granted"] is False)
    blocked_lower = fk.check_path(lower_qs, [[.012, .013]] * len(lower_qs), **{
        **temporary_arguments, "observed_obstacles": {"red": [.4, 0.], "blue": [.409732, .055]}})
    check("temporary_descriptor_never_exempts_other_observed_objects", not blocked_lower["passed"] and
          any(row["pair"]["obstacle"] == "block_blue_g" for row in blocked_lower["violations"]))
    check("model_and_primary_MjData_are_byte_unchanged", before == content_hash())
    return {"schema_version": 1, "role": "static_MJCF_FK_geometry_contract_not_robot_physics",
        "passed": all(checks.values()), "check_count": len(checks), "checks": checks,
        "robot_trials": 0, "physics_steps": 0,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                          ("manipulation_geometry_r6.py", "validate_manipulation_geometry_r6.py", "scene.xml")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    target = ROOT / args.output
    if target.exists():
        raise FileExistsError("preserve earlier contract checks; use a new output")
    result = run_checks()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": result["passed"], "checks": result["check_count"], "output": str(target)}))


if __name__ == "__main__":
    main()
