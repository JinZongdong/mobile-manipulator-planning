"""Isolated checks for the P1-v5 pairwise motion bound. Does not patch the auditor."""
from __future__ import annotations

from pathlib import Path
import math
import os
import shutil
import tempfile
import unittest

import numpy as np

from config import BLOCK_HALF
from manipulation_geometry_r6 import ManipulatorGeometry, snapshot_proprioception
from p1v5_manipulation_geometry import (
    WORLD_OR_CHASSIS_FIXED_OBSTACLES, _FROZEN_CHECK_PATH,
    arrival_and_bounds, existing_rigid_same_site_body,
    install_p1v5_interval_bound, pair_multiplier, payload_is_tool_frame_rigid,
    p1v5_check_path,
)


def _load_model():
    import mujoco
    root = Path(__file__).resolve()
    # file lives at code/validation/... ; models/ is project root
    project = None
    for parent in root.parents:
        candidate = parent / "models" / "scene.xml"
        if candidate.exists():
            project = parent
            break
    if project is None:
        raise FileNotFoundError("models/scene.xml not found")
    # MuJoCo's parser may fail on non-ASCII paths; copy to a temp ASCII path.
    tmp = Path(tempfile.mkdtemp(prefix="p1v5bound_"))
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


class PairMultiplierTests(unittest.TestCase):
    def test_world_and_chassis_fixed_use_one(self):
        for obstacle in sorted(WORLD_OR_CHASSIS_FIXED_OBSTACLES):
            item = {"pair": {"moving_geom": "palm_g", "obstacle": obstacle},
                    "category": "floor" if obstacle == "floor" else "fixed_obstacle"}
            self.assertEqual(pair_multiplier(item, None), 1, obstacle)

    def test_observed_cubes_use_one(self):
        item = {"pair": {"moving_geom": "palm_g", "obstacle": "block_red_g"},
                "category": "observed_non_target"}
        self.assertEqual(pair_multiplier(item, None), 1)
        item = {"pair": {"moving_geom": "payload_red", "obstacle": "block_blue_g"},
                "category": "payload_non_target"}
        self.assertEqual(pair_multiplier(item, {"offset_tool_m": [0, 0, 0.01],
                                               "rotation_tool": np.eye(3).tolist()}), 1)

    def test_turret_hand_uses_one_but_is_not_world_fixed(self):
        self.assertNotIn("turret_g", WORLD_OR_CHASSIS_FIXED_OBSTACLES)
        item = {"pair": {"moving_geom": "palm_g", "obstacle": "turret_g"},
                "category": "self_obstacle"}
        self.assertEqual(pair_multiplier(item, None), 1)

    def test_turret_tool_frame_payload_uses_one(self):
        payload = {"offset_tool_m": [0., 0., -0.0185],
                   "rotation_tool": np.eye(3).tolist()}
        self.assertTrue(payload_is_tool_frame_rigid(payload))
        item = {"pair": {"moving_geom": "payload_yellow", "obstacle": "turret_g"},
                "category": "payload_environment"}
        self.assertEqual(pair_multiplier(item, payload), 1)

    def test_turret_world_frame_payload_stays_at_two(self):
        payload = {"offset_world_m": [0., 0., 0.01],
                   "rotation_world": np.eye(3).tolist()}
        self.assertFalse(payload_is_tool_frame_rigid(payload))
        item = {"pair": {"moving_geom": "payload_yellow", "obstacle": "turret_g"},
                "category": "payload_environment"}
        self.assertEqual(pair_multiplier(item, payload), 2)

    def test_non_rigid_payload_palm_stays_at_two(self):
        item = {"pair": {"moving_geom": "payload_red", "obstacle": "finger_left_pad_g"},
                "category": "payload_palm_wrist"}
        payload = {"offset_tool_m": [0., 0., -0.0185],
                   "rotation_tool": np.eye(3).tolist()}
        self.assertEqual(pair_multiplier(item, payload), 2)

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


class ArrivalAndEscapeTests(unittest.TestCase):
    def test_arrival_matches_frozen_formula_half_of_B2(self):
        class _G:
            reach_bound_m = 1.0263717320087336
        q0 = np.zeros(4)
        q1 = np.asarray([0.2, -0.1, 0.3, -0.25])
        g0 = np.zeros(2)
        g1 = np.asarray([0.01, 0.01])
        qpath = [q0, q1]
        grips = [g0, g1]
        payload = {"offset_tool_m": [0., 0., -0.0185]}
        terms = arrival_and_bounds(_G(), qpath, grips, 0, 0.25, 0.75, payload)
        angular = float(np.sum(np.abs(q1 - q0)))
        sliding = float(np.max(np.abs(g1 - g0)))
        reach = 1.0263717320087336 + 0.0185 + 0.052
        arrival = reach * angular + sliding
        scale = 0.5
        self.assertAlmostEqual(terms["arrival"], arrival, places=12)
        self.assertAlmostEqual(terms["M"], scale * arrival, places=12)
        self.assertAlmostEqual(terms["B2"], scale * 2. * arrival, places=12)
        self.assertAlmostEqual(terms["B2"], 2. * terms["M"], places=12)

    def test_escape_quantum_rejects_M_substitution(self):
        # Construct M <= 0.004 < B2. Finishing on M would loosen the 4 mm rule.
        m_bound = 0.003
        b2 = 0.006
        interval_clear = True
        escape = True
        finish_with_b2 = interval_clear and (not escape or b2 <= 0.004)
        finish_if_m_were_used = interval_clear and (not escape or m_bound <= 0.004)
        self.assertFalse(finish_with_b2)
        self.assertTrue(finish_if_m_were_used)
        self.assertGreater(b2, 0.004)
        self.assertLessEqual(m_bound, 0.004)


class GeometryPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data, cls.tmp = _load_model()
        install_p1v5_interval_bound()
        cls.geometry = ManipulatorGeometry(cls.model)
        cls.env = _Env(cls.model, cls.data)
        cls.proprio = snapshot_proprioception(cls.env)
        import mujoco
        # three cubes from the MJCF defaults, at support z=0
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

    def test_measured_gap_shrinkage_does_not_exceed_M_for_world_fixed_pairs(self):
        q0 = np.asarray(self.proprio["arm_qpos"], float)
        # Stay inside limits; a modest coordinated motion.
        q1 = q0 + np.asarray([0.35, -0.25, 0.30, -0.20])
        g0 = np.asarray(self.proprio["gripper_qpos"], float)
        g1 = np.minimum(g0 + 0.01, 0.025)
        qpath = [q0, q1]
        grips = [g0, g1]
        kwargs = self._kwargs()
        terms = arrival_and_bounds(self.geometry, qpath, grips, 0, 0., 1., None)
        # Dense inspect samples, independent of the certificate.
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
            key = (item0["pair"]["moving_geom"], obstacle)
            gaps = []
            for row in samples:
                match = next(p for p in row["pairs"]
                             if (p["pair"]["moving_geom"], p["pair"]["obstacle"]) == key)
                gaps.append(match["gap_m"])
            start, end = gaps[0], gaps[-1]
            drop_from_start = max(start - g for g in gaps)
            drop_from_end = max(end - g for g in gaps)
            # Path-length bound must cover the one-sided gap drop.
            slop = 1e-9 + 1e-9 * max(1., terms["M"])
            if drop_from_start > terms["M"] + slop or drop_from_end > terms["M"] + slop:
                exceeded.append({"pair": key, "M": terms["M"],
                                 "drop_from_start": drop_from_start,
                                 "drop_from_end": drop_from_end})
        self.assertEqual(exceeded, [], msg=f"new bound underestimated motion: {exceeded}")

    def test_constructed_collision_is_rejected_by_both(self):
        q0 = np.asarray(self.proprio["arm_qpos"], float)
        # j1 > 0 folds the arm toward the floor; this endpoint is a known
        # physical_geometry_clearance failure (negative floor/self gap).
        q1 = q0.copy()
        q1[1] = 0.70
        q1[2] = 0.0
        g = np.asarray(self.proprio["gripper_qpos"], float)
        kwargs = self._kwargs()
        p1v5 = p1v5_check_path(self.geometry, [q0, q1], [g, g], **kwargs)
        frozen = _FROZEN_CHECK_PATH(self.geometry, [q0, q1], [g, g], **kwargs)
        self.assertFalse(p1v5.get("passed"), p1v5)
        self.assertFalse(frozen.get("passed"), frozen)
        # If p1v5 had certified a path frozen R6 rejects, the official
        # candidate would be unsafe and must not be pre-registered.
        if p1v5.get("passed") and not frozen.get("passed"):
            self.fail("p1v5 certified a path that frozen R6 rejected: "
                      f"p1v5={p1v5.get('reason')} r6={frozen.get('reason')} "
                      f"detail={frozen.get('detail')}")

    def test_installed_check_path_is_p1v5(self):
        self.assertIs(ManipulatorGeometry.check_path, p1v5_check_path)


if __name__ == "__main__":
    unittest.main()
