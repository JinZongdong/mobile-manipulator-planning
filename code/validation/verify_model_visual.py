"""Render a few oblique model-inspection views without changing the simulator.

The images are diagnostic artefacts for checking proportions, wheel mounting and
gripper geometry.  They deliberately use the same ``SimEnv`` and ``scene.xml``
as the normal task runner.
"""
from pathlib import Path

import cv2
import mujoco
import numpy as np

from config import BLOCK_HALF, BLOCK_TOP, LIFT_Z, STOP_DISTANCE
from control import Controller
from sim import SimEnv


OUT_DIR = Path(__file__).resolve().parent / "output" / "model_rebuild"


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"failed to write {path}")
    path.write_bytes(encoded.tobytes())


def set_view(env: SimEnv, azimuth: float, elevation: float, distance: float) -> None:
    chassis = env.data.xpos[env.chassis_body]
    env.viewer_cam.lookat[:] = chassis + np.array([0.0, 0.0, 0.20])
    env.viewer_cam.azimuth = azimuth
    env.viewer_cam.elevation = elevation
    env.viewer_cam.distance = distance


def main() -> None:
    env = SimEnv(render=True, width=1200, height=800, carry_mode="physical")
    try:
        # Let the chassis, suspension and arm settle before inspection.
        env.step(1200)

        set_view(env, azimuth=140.0, elevation=-22.0, distance=1.20)
        save_rgb(OUT_DIR / "model_oblique_front_left.png", env.render())

        set_view(env, azimuth=-40.0, elevation=-20.0, distance=1.15)
        save_rgb(OUT_DIR / "model_oblique_rear_right.png", env.render())

        # Tight three-quarter view of one suspension corner.  The carrier,
        # short axle, hub and rotating wheel must all be visible in one frame;
        # this guards against the old visual failure where wheels appeared to
        # float beside the chassis even though a joint existed in the XML.
        wheel_fl = env.model.body("wheel_fl").id
        env.viewer_cam.lookat[:] = env.data.xpos[wheel_fl] + np.array(
            [0.0, 0.0, 0.025])
        env.viewer_cam.azimuth = 220.0
        env.viewer_cam.elevation = -10.0
        env.viewer_cam.distance = 0.34
        save_rgb(OUT_DIR / "wheel_axle_closeup.png", env.render())

        # A repeatable, moderately extended arm pose exposes both links, wrist,
        # fingers and their relation to the chassis without editing scene.xml.
        arm_pose = np.radians([25.0, -42.0, 78.0, -36.0])
        env.data.qpos[env.arm_qpos_idx] = arm_pose
        env.data.ctrl[env.ctrl_arm] = arm_pose
        env.data.ctrl[env.ctrl_grip] = 0.0
        mujoco.mj_forward(env.model, env.data)
        env.step(600)
        set_view(env, azimuth=125.0, elevation=-18.0, distance=1.15)
        save_rgb(OUT_DIR / "model_arm_and_open_gripper.png", env.render())

        # Reproduce the project's contact-only gripper acceptance setup, then
        # photograph the held block after a complete lift with no weld or
        # kinematic pose writeback.
        env.reset()
        target = env.chassis_xy().copy() + np.array([STOP_DISTANCE, 0.0])
        for color, xyz in {
            "yellow": (target[0], target[1], BLOCK_HALF + 0.002),
            "red": (0.95, 0.95, BLOCK_HALF + 0.002),
            "blue": (0.95, -0.95, BLOCK_HALF + 0.002),
        }.items():
            env.data.qpos[env.block_qpos[color]] = np.array(
                [*xyz, 1.0, 0.0, 0.0, 0.0])
            env.data.qvel[env.block_qvel[color]] = 0.0
        mujoco.mj_forward(env.model, env.data)
        env.step(600)
        grasp_ok, _ = Controller(env).pick(
            target, "yellow", BLOCK_TOP, lift_z=LIFT_Z)
        if not grasp_ok:
            raise RuntimeError("contact-only physical grasp did not pass")

        chassis = env.data.xpos[env.chassis_body]
        tool = env.tool_pos()
        env.viewer_cam.lookat[:] = 0.55 * chassis + 0.45 * tool
        env.viewer_cam.lookat[2] += 0.10
        env.viewer_cam.azimuth = 135.0
        env.viewer_cam.elevation = -18.0
        env.viewer_cam.distance = 1.05
        save_rgb(OUT_DIR / "model_physical_grasp.png", env.render())

        env.viewer_cam.lookat[:] = tool
        env.viewer_cam.azimuth = 105.0
        env.viewer_cam.elevation = -8.0
        env.viewer_cam.distance = 0.27
        save_rgb(OUT_DIR / "gripper_closeup_physical.png", env.render())

        print(f"saved diagnostic views to: {OUT_DIR}")
    finally:
        env.close_visual()


if __name__ == "__main__":
    main()
