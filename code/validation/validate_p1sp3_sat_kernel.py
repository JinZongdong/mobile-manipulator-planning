"""Identity and speed checks for the P1-SP3 SAT kernel. Does not patch the auditor."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import time
import unittest

import numpy as np

from control import Controller
import manipulation_geometry_r6 as frozen_geom
from manipulation_geometry_r6 import ManipulatorGeometry
from p1sp3_manipulation_geometry import (
    _FROZEN_SAT, install_p1sp3_sat_kernel, restore_frozen_sat_helpers,
    sat_projection_gap_fast,
)


def _load_model():
    import mujoco
    project = None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "models" / "scene.xml"
        if candidate.exists():
            project = parent
            break
    if project is None:
        raise FileNotFoundError("models/scene.xml not found")
    tmp = Path(tempfile.mkdtemp(prefix="p1sp3sat_"))
    dest = tmp / "scene.xml"
    shutil.copyfile(project / "models" / "scene.xml", dest)
    model = mujoco.MjModel.from_xml_path(str(dest))
    return model, tmp


def _pair_map(result):
    return {
        item["pair"]["moving_geom"] + "|" + item["pair"]["obstacle"]: item
        for item in result.get("pairs") or []
    }


class SatKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.tmp = _load_model()
        cls.geom = ManipulatorGeometry(cls.model)
        cls.proprio = {
            "chassis_position_m": [0.0, 0.0, 0.0],
            "chassis_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "arm_qpos": [0.0, -0.2, 1.0, -0.8],
            "gripper_qpos": [0.0, 0.0],
        }

    def test_sat_matches_frozen_on_random_axes(self):
        rng = np.random.default_rng(0)
        worst = 0.0
        for _ in range(200):
            axes_a = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            if np.linalg.det(axes_a) < 0:
                axes_a[:, 0] *= -1
            axes_b = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            if np.linalg.det(axes_b) < 0:
                axes_b[:, 0] *= -1
            half_a = rng.uniform(0.01, 0.08, size=3)
            half_b = rng.uniform(0.01, 0.08, size=3)
            delta = rng.normal(size=3)
            raw = frozen_geom._sat_axes(axes_a, axes_b)
            frozen = _FROZEN_SAT(delta, axes_a, half_a, axes_b, half_b, raw)
            fast = sat_projection_gap_fast(delta, axes_a, half_a, axes_b, half_b, raw)
            worst = max(worst, abs(frozen - fast))
            self.assertLess(abs(frozen - fast), 1e-12)
        self.assertLess(worst, 1e-12)

    def test_inspect_and_check_path_match_before_install(self):
        restore_frozen_sat_helpers()
        base = np.array([0.0, 0.0, 0.29])
        rotation = np.eye(3)
        q_high = Controller.ik_for_base([0.40, 0.00, 0.24], base, rotation)
        q_low = Controller.ik_for_base([0.40, 0.00, frozen_geom.GRASP_TOOL_Z], base, rotation)
        self.assertIsNotNone(q_high)
        self.assertIsNotNone(q_low)
        cases = []
        for yaw in (0.0, 0.8, -1.2):
            for known in (False, True):
                obstacles = {
                    "red": {"xy_m": [0.40, 0.00], "orientation_known": known},
                    "blue": {"xy_m": [0.55, 0.12], "orientation_known": known},
                    "yellow": {"xy_m": [0.18, -0.42], "orientation_known": known},
                }
                kwargs = dict(
                    proprioception=self.proprio, observed_obstacles=obstacles,
                    allowed_target="red", base_xy=[0.0, -0.42], base_yaw=yaw)
                inspect_frozen = self.geom.inspect(q_low, [0.0, 0.0], **kwargs)
                path_frozen = self.geom.check_path(
                    [q_high, q_low], [[0.0, 0.0], [0.0, 0.0]],
                    max_samples=1025, **kwargs)
                cases.append((kwargs, q_high, q_low, inspect_frozen, path_frozen))

        install_p1sp3_sat_kernel()
        self.assertIs(frozen_geom._sat_projection_gap, sat_projection_gap_fast)
        for kwargs, q_high, q_low, inspect_frozen, path_frozen in cases:
            inspect_fast = self.geom.inspect(q_low, [0.0, 0.0], **kwargs)
            self.assertEqual(inspect_fast["passed"], inspect_frozen["passed"])
            self.assertEqual(inspect_fast["reason"], inspect_frozen["reason"])
            self.assertEqual(inspect_fast["closest_pair"], inspect_frozen["closest_pair"])
            self.assertAlmostEqual(inspect_fast["minimum_slack_m"],
                                   inspect_frozen["minimum_slack_m"], delta=1e-12)
            self.assertAlmostEqual(inspect_fast["min_gap_m"],
                                   inspect_frozen["min_gap_m"], delta=1e-12)
            frozen_pairs = _pair_map(inspect_frozen)
            fast_pairs = _pair_map(inspect_fast)
            self.assertEqual(set(frozen_pairs), set(fast_pairs))
            for key, row in frozen_pairs.items():
                self.assertAlmostEqual(row["gap_m"], fast_pairs[key]["gap_m"], delta=1e-12)
                self.assertAlmostEqual(row["slack_m"], fast_pairs[key]["slack_m"], delta=1e-12)
            path_fast = self.geom.check_path(
                [q_high, q_low], [[0.0, 0.0], [0.0, 0.0]],
                max_samples=1025, **kwargs)
            self.assertEqual(path_fast.get("passed"), path_frozen.get("passed"))
            self.assertEqual(path_fast.get("sample_count"), path_frozen.get("sample_count"))
            if path_frozen.get("passed"):
                self.assertAlmostEqual(path_fast["min_gap_m"], path_frozen["min_gap_m"],
                                       delta=1e-12)

    def test_inspect_is_not_slower(self):
        obstacles = {"red": [0.40, 0.00], "blue": [0.55, 0.12], "yellow": [0.18, -0.42]}
        kwargs = dict(
            proprioception=self.proprio, observed_obstacles=obstacles,
            allowed_target="red", base_xy=[0.0, -0.42], base_yaw=0.8)
        q = Controller.ik_for_base(
            [0.40, 0.00, frozen_geom.GRASP_TOOL_Z],
            np.array([0.0, 0.0, 0.29]), np.eye(3))
        restore_frozen_sat_helpers()
        for _ in range(8):
            self.geom.inspect(q, [0.0, 0.0], **kwargs)
        started = time.perf_counter()
        for _ in range(80):
            self.geom.inspect(q, [0.0, 0.0], **kwargs)
        frozen_s = time.perf_counter() - started
        install_p1sp3_sat_kernel()
        for _ in range(8):
            self.geom.inspect(q, [0.0, 0.0], **kwargs)
        started = time.perf_counter()
        for _ in range(80):
            self.geom.inspect(q, [0.0, 0.0], **kwargs)
        fast_s = time.perf_counter() - started
        self.assertLess(fast_s, frozen_s)
        self.assertGreater(frozen_s / fast_s, 1.15)


if __name__ == "__main__":
    unittest.main()
