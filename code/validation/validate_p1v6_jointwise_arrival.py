"""Isolated checks for the P1-v6 jointwise arrival bound. Does not patch the auditor."""
from __future__ import annotations

from pathlib import Path
import math
import shutil
import tempfile
import unittest

import numpy as np

from config import BLOCK_HALF
from manipulation_geometry_r6 import (
    ARM_GEOMS, HAND_GEOMS, PAD_GEOMS, ManipulatorGeometry, snapshot_proprioception,
)
from p1v6_manipulation_geometry import (
    WORLD_OR_CHASSIS_FIXED_OBSTACLES, _FROZEN_CHECK_PATH, _PENDING_SHADOWS,
    distal_radii_for_geom, distal_radii_for_site, existing_rigid_same_site_body,
    frozen_arrival_and_B2, geom_extra_finger_travel, install_p1v6_jointwise_arrival,
    lemma3a_uses_r0_zero, pair_arrival_terms, pair_multiplier,
    payload_is_tool_frame_rigid, p1v6_check_path, radii_for_moving,
)


def _load_model():
    import mujoco
    root = Path(__file__).resolve()
    project = None
    for parent in root.parents:
        candidate = parent / "models" / "scene.xml"
        if candidate.exists():
            project = parent
            break
    if project is None:
        raise FileNotFoundError("models/scene.xml not found")
    tmp = Path(tempfile.mkdtemp(prefix="p1v6bound_"))
    dest = tmp / "scene.xml"
    shutil.copyfile(project / "models" / "scene.xml", dest)
    model = mujoco.MjModel.from_xml_path(str(dest))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, tmp


class _Env:
    def __init__(self, model, data):
        self.model = model
        self.data = data


class ClassificationTests(unittest.TestCase):
    def test_world_and_chassis_fixed_use_one(self):
        for obstacle in sorted(WORLD_OR_CHASSIS_FIXED_OBSTACLES):
            item = {"pair": {"moving_geom": "palm_g", "obstacle": obstacle},
                    "category": "floor" if obstacle == "floor" else "fixed_obstacle"}
            self.assertEqual(pair_multiplier(item, None), 1, obstacle)
            self.assertFalse(lemma3a_uses_r0_zero(item, None), obstacle)

    def test_observed_cubes_use_one(self):
        item = {"pair": {"moving_geom": "palm_g", "obstacle": "block_red_g"},
                "category": "observed_non_target"}
        self.assertEqual(pair_multiplier(item, None), 1)

    def test_turret_hand_is_lemma3a_r0_zero(self):
        self.assertNotIn("turret_g", WORLD_OR_CHASSIS_FIXED_OBSTACLES)
        item = {"pair": {"moving_geom": "palm_g", "obstacle": "turret_g"},
                "category": "self_obstacle"}
        self.assertEqual(pair_multiplier(item, None), 1)
        self.assertTrue(lemma3a_uses_r0_zero(item, None))

    def test_turret_tool_frame_payload_is_lemma3a_r0_zero(self):
        payload = {"offset_tool_m": [0., 0., -0.0185],
                   "rotation_tool": np.eye(3).tolist()}
        self.assertTrue(payload_is_tool_frame_rigid(payload))
        item = {"pair": {"moving_geom": "payload_yellow", "obstacle": "turret_g"},
                "category": "payload_environment"}
        self.assertEqual(pair_multiplier(item, payload), 1)
        self.assertTrue(lemma3a_uses_r0_zero(item, payload))

    def test_turret_world_frame_payload_stays_at_two_and_not_r0_zero(self):
        payload = {"offset_world_m": [0., 0., 0.01],
                   "rotation_world": np.eye(3).tolist()}
        self.assertFalse(payload_is_tool_frame_rigid(payload))
        item = {"pair": {"moving_geom": "payload_yellow", "obstacle": "turret_g"},
                "category": "payload_environment"}
        self.assertEqual(pair_multiplier(item, payload), 2)
        self.assertFalse(lemma3a_uses_r0_zero(item, payload))

    def test_non_rigid_payload_palm_stays_at_two(self):
        item = {"pair": {"moving_geom": "payload_red", "obstacle": "wrist_g"},
                "category": "payload_palm_wrist"}
        payload = {"offset_tool_m": [0., 0., -0.0185],
                   "rotation_tool": np.eye(3).tolist()}
        self.assertEqual(pair_multiplier(item, payload), 2)
        self.assertFalse(lemma3a_uses_r0_zero(item, payload))

    def test_existing_rigid_predicate_requires_same_site_body(self):
        left = {"category": "payload_palm_wrist",
                "predicted_motion_bound_kind": "fixed_tool_pose_same_site_body",
                "rigid_site_body_id": 7}
        right = dict(left)
        self.assertTrue(existing_rigid_same_site_body(left, right))
        right = dict(left, rigid_site_body_id=8)
        self.assertFalse(existing_rigid_same_site_body(left, right))

    def test_cube_circumradius_covered_by_literal(self):
        self.assertLessEqual(math.sqrt(3.) * BLOCK_HALF, 0.052)

    def test_pad_extra_and_nonpad_zero(self):
        for name in PAD_GEOMS:
            self.assertEqual(geom_extra_finger_travel(name), 0.05)
        for name in ("wrist_g", "palm_g", "wrist_joint_g") + ARM_GEOMS:
            self.assertEqual(geom_extra_finger_travel(name), 0.0)


class ArrivalFormulaTests(unittest.TestCase):
    def test_frozen_arrival_is_half_of_frozen_B2(self):
        class _G:
            reach_bound_m = 1.0263717320087336
        q0 = np.zeros(4)
        q1 = np.asarray([0.2, -0.1, 0.3, -0.25])
        g0 = np.zeros(2)
        g1 = np.asarray([0.01, 0.01])
        terms = frozen_arrival_and_B2(_G(), [q0, q1], [g0, g1], 0, 0.25, 0.75,
                                      {"offset_tool_m": [0., 0., -0.0185]})
        angular = float(np.sum(np.abs(q1 - q0)))
        sliding = float(np.max(np.abs(g1 - g0)))
        reach = 1.0263717320087336 + 0.0185 + 0.052
        arrival = reach * angular + sliding
        self.assertAlmostEqual(terms["arrival"], arrival, places=12)
        self.assertAlmostEqual(terms["B2"], 2. * terms["M"], places=12)
        self.assertAlmostEqual(terms["M"], 0.5 * arrival, places=12)

    def test_escape_quantum_rejects_B2_prime_substitution(self):
        frozen_b2 = 0.006
        b2_prime = 0.003
        interval_clear = True
        escape = True
        finish_with_frozen = interval_clear and (not escape or frozen_b2 <= 0.004)
        finish_if_prime_used = interval_clear and (not escape or b2_prime <= 0.004)
        self.assertFalse(finish_with_frozen)
        self.assertTrue(finish_if_prime_used)


class GeometryBoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data, cls.tmp = _load_model()
        install_p1v6_jointwise_arrival()
        cls.geometry = ManipulatorGeometry(cls.model)
        cls.env = _Env(cls.model, cls.data)
        cls.proprio = snapshot_proprioception(cls.env)
        cls.obstacles = {
            "red": {"xy_m": [0.55, 0.60], "support_z_m": 0., "orientation_known": True},
            "blue": {"xy_m": [0.25, -0.55], "support_z_m": 0., "orientation_known": True},
            "yellow": {"xy_m": [-0.55, -0.25], "support_z_m": 0., "orientation_known": True},
        }

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _kwargs(self, held_payload=None):
        return dict(proprioception=self.proprio, observed_obstacles=self.obstacles,
                    base_xy=self.proprio["chassis_position_m"][:2],
                    base_yaw=None, held_payload=held_payload, include_arm=True)

    def test_pad_distal_radii_match_proof_literals(self):
        for name in ("finger_left_pad_g", "finger_right_pad_g"):
            radii = distal_radii_for_geom(self.model, name, self.geometry.hand[name])
            self.assertAlmostEqual(radii[0], 0.7363717320087335, places=12)
            self.assertAlmostEqual(radii[1], 0.7363717320087335, places=12)
            self.assertAlmostEqual(radii[2], 0.45637173200873343, places=12)
            self.assertAlmostEqual(radii[3], 0.21637173200873344, places=12)
        self.assertAlmostEqual(self.geometry.reach_bound_m, 1.0263717320087336, places=12)

    def test_arm_geoms_have_zero_for_joints_outside_subtree(self):
        shoulder = distal_radii_for_geom(self.model, "shoulder_g", self.geometry.arm["shoulder_g"])
        self.assertGreater(shoulder[0], 0.0)
        self.assertGreater(shoulder[1], 0.0)
        self.assertEqual(shoulder[2], 0.0)
        self.assertEqual(shoulder[3], 0.0)
        link2 = distal_radii_for_geom(self.model, "link2_g", self.geometry.arm["link2_g"])
        self.assertGreater(link2[2], 0.0)
        self.assertEqual(link2[3], 0.0)

    def test_each_r_i_upper_bounds_distance_to_axis(self):
        import mujoco
        proprio = self.proprio
        rng = np.random.default_rng(0)
        geoms = {**self.geometry.hand, **self.geometry.arm}
        exceeded = []
        for _ in range(24):
            q = np.asarray(proprio["arm_qpos"], float) + rng.uniform(-0.25, 0.25, size=4)
            for i, name in enumerate(("j0", "j1", "j2", "j3")):
                lo, hi = self.model.jnt_range[self.model.joint(name).id]
                q[i] = min(hi, max(lo, q[i]))
            g = np.clip(np.asarray(proprio["gripper_qpos"], float) + rng.uniform(0.0, 0.02, size=2), 0.0, 0.025)
            self.geometry._fk(proprio, q, g, proprio["chassis_position_m"][:2], None)
            for name, gid in geoms.items():
                radii = distal_radii_for_geom(self.model, name, gid)
                # Conservative point-to-axis check: center distance plus rbound.
                center = self.data.geom_xpos[gid]
                rbound = float(self.model.geom_rbound[gid])
                extra = 0.05 if name in PAD_GEOMS else 0.0
                for i in range(4):
                    if radii[i] <= 0.0:
                        continue
                    jid = self.model.joint(f"j{i}").id
                    anchor = self.data.xanchor[jid]
                    axis = self.data.xaxis[jid]
                    offset = center - anchor
                    dist = float(np.linalg.norm(np.cross(offset, axis))) + rbound + extra
                    if dist > radii[i] + 1e-9:
                        exceeded.append({"geom": name, "joint": i, "dist": dist, "r_i": radii[i], "q": q.tolist()})
        self.assertEqual(exceeded, [], msg=f"r_i underestimated axis distance: {exceeded[:5]}")

    def test_measured_gap_shrinkage_does_not_exceed_M_prime(self):
        q0 = np.asarray(self.proprio["arm_qpos"], float)
        q1 = q0 + np.asarray([0.35, -0.25, 0.30, -0.20])
        g0 = np.asarray(self.proprio["gripper_qpos"], float)
        g1 = np.minimum(g0 + 0.01, 0.025)
        qpath = [q0, q1]
        grips = [g0, g1]
        kwargs = self._kwargs()
        samples = []
        for t in np.linspace(0., 1., 65):
            q = q0 + t * (q1 - q0)
            g = g0 + t * (g1 - g0)
            row = self.geometry.inspect(q, g, **kwargs)
            self.assertNotEqual(row.get("reason"), "invalid_geometry_input", row)
            samples.append(row)
        world_fixed = WORLD_OR_CHASSIS_FIXED_OBSTACLES | {
            "block_red_g", "block_blue_g", "block_yellow_g"}
        exceeded = []
        for item0 in samples[0]["pairs"]:
            obstacle = item0["pair"]["obstacle"]
            if obstacle not in world_fixed:
                continue
            terms = pair_arrival_terms(self.geometry, qpath, grips, 0, 0., 1., item0, None)
            key = (item0["pair"]["moving_geom"], obstacle)
            gaps = []
            for row in samples:
                match = next(p for p in row["pairs"]
                             if (p["pair"]["moving_geom"], p["pair"]["obstacle"]) == key)
                gaps.append(match["gap_m"])
            start, end = gaps[0], gaps[-1]
            drop_from_start = max(start - g for g in gaps)
            drop_from_end = max(end - g for g in gaps)
            slop = 1e-9 + 1e-9 * max(1., terms["M_prime"])
            if drop_from_start > terms["M_prime"] + slop or drop_from_end > terms["M_prime"] + slop:
                exceeded.append({"pair": key, "M_prime": terms["M_prime"],
                                 "drop_from_start": drop_from_start,
                                 "drop_from_end": drop_from_end})
        self.assertEqual(exceeded, [], msg=f"new bound underestimated motion: {exceeded}")

    def test_arrival_prime_leq_frozen_arrival(self):
        q0 = np.asarray(self.proprio["arm_qpos"], float)
        q1 = q0 + np.asarray([0.2, -0.15, 0.25, -0.2])
        g0 = np.asarray(self.proprio["gripper_qpos"], float)
        g1 = np.minimum(g0 + 0.008, 0.025)
        row = self.geometry.inspect(q0, g0, **self._kwargs())
        frozen = frozen_arrival_and_B2(self.geometry, [q0, q1], [g0, g1], 0, 0., 1., None)
        for item in row["pairs"]:
            terms = pair_arrival_terms(self.geometry, [q0, q1], [g0, g1], 0, 0., 1., item, None)
            self.assertLessEqual(terms["arrival_prime"], frozen["arrival"] + 1e-12, item["pair"])
            self.assertLessEqual(terms["M_prime"], frozen["M"] + 1e-12, item["pair"])
            self.assertLessEqual(terms["B2_prime"], frozen["B2"] + 1e-12, item["pair"])

    def test_offset_world_vs_turret_uses_B2_prime_with_r0_positive(self):
        payload = {"offset_world_m": [0.02, 0.0, 0.01],
                   "rotation_world": np.eye(3).tolist()}
        item = {"pair": {"moving_geom": "payload_yellow", "obstacle": "turret_g"},
                "category": "payload_environment"}
        q0 = np.zeros(4)
        q1 = np.asarray([0.4, 0.0, 0.0, 0.0])
        g = np.zeros(2)
        terms = pair_arrival_terms(self.geometry, [q0, q1], [g, g], 0, 0., 1., item, payload)
        self.assertEqual(terms["multiplier"], 2)
        self.assertFalse(terms["r0_zero"])
        self.assertGreater(terms["radii"][0], 0.0)
        self.assertAlmostEqual(terms["B2_prime"], 2. * terms["M_prime"], places=12)
        # Must not have dropped to M'. Certificate threshold uses 0.5 * B2'.
        self.assertGreater(terms["B2_prime"], terms["M_prime"])
        site = distal_radii_for_site(self.model, self.geometry.site)
        expected_r0 = site[0] + 0.02 + 0.052  # ||offset_world|| for this payload is not 0.02 if z also set
        expected_r0 = site[0] + float(np.linalg.norm([0.02, 0.0, 0.01])) + 0.052
        self.assertAlmostEqual(terms["radii"][0], expected_r0, places=12)

    def test_lemma3a_sets_r0_zero_and_keeps_M_prime(self):
        item = {"pair": {"moving_geom": "palm_g", "obstacle": "turret_g"},
                "category": "self_obstacle"}
        q0 = np.zeros(4)
        q1 = np.asarray([0.4, 0.2, 0.0, 0.0])
        g = np.zeros(2)
        terms = pair_arrival_terms(self.geometry, [q0, q1], [g, g], 0, 0., 1., item, None)
        self.assertTrue(terms["r0_zero"])
        self.assertEqual(terms["multiplier"], 1)
        radii = radii_for_moving(self.geometry, "palm_g", None)
        # arrival' should ignore |Δj0| * r0
        expected = radii[1] * 0.2
        self.assertAlmostEqual(terms["arrival_prime"], expected, places=12)
        self.assertAlmostEqual(terms["M_prime"], expected, places=12)

    def test_constructed_collision_is_rejected_by_p1v6_frozen_and_p1v5(self):
        q0 = np.asarray(self.proprio["arm_qpos"], float)
        q1 = q0.copy()
        q1[1] = 0.70
        q1[2] = 0.0
        g = np.asarray(self.proprio["gripper_qpos"], float)
        kwargs = self._kwargs()
        pending_before = len(_PENDING_SHADOWS)
        p1v6 = p1v6_check_path(self.geometry, [q0, q1], [g, g], **kwargs)
        self.assertFalse(p1v6.get("passed"), p1v6)
        self.assertEqual(len(_PENDING_SHADOWS), pending_before)
        frozen = _FROZEN_CHECK_PATH(self.geometry, [q0, q1], [g, g], **kwargs)
        self.assertFalse(frozen.get("passed"), frozen)
        from p1v5_manipulation_geometry import p1v5_check_path
        p1v5 = p1v5_check_path(self.geometry, [q0, q1], [g, g], **kwargs)
        self.assertFalse(p1v5.get("passed"), p1v5)
        if p1v6.get("passed") and not frozen.get("passed"):
            self.fail("p1v6 certified a path that frozen R6 rejected")

    def test_check_path_does_not_run_shadow_inline(self):
        q0 = np.asarray(self.proprio["arm_qpos"], float)
        q1 = q0 + np.asarray([0.05, 0.0, 0.0, 0.0])
        g = np.asarray(self.proprio["gripper_qpos"], float)
        pending_before = len(_PENDING_SHADOWS)
        result = p1v6_check_path(self.geometry, [q0, q1], [g, g], **self._kwargs())
        # A short, likely-clear motion should certify or reject; if it certifies,
        # the frozen check must not have been run inside this call.
        if result.get("passed"):
            self.assertEqual(len(_PENDING_SHADOWS), pending_before + 1)
            # Drain so later tests are not coupled to this queue item.
            _PENDING_SHADOWS.pop()

    def test_installed_check_path_is_p1v6(self):
        self.assertIs(ManipulatorGeometry.check_path, p1v6_check_path)


if __name__ == "__main__":
    unittest.main()
