"""Single recommended command-line entry for the current project."""
from __future__ import annotations

import argparse
import sys


def _option_value(arguments, name, default):
    try:
        index = arguments.index(name)
    except ValueError:
        return default
    return arguments[index + 1] if index + 1 < len(arguments) else default


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--system", choices=("ub4.7", "ub4.7-estimated"),
        default="ub4.7")
    known, remaining = parser.parse_known_args(sys.argv[1:])
    sys.argv = [sys.argv[0], *remaining]

    perception_mode = (
        "sim_truth_degraded_no_render" if "--no-render" in remaining
        else "fixed_rgb_with_active_reobservation")
    carry_mode = _option_value(remaining, "--carry-mode", "assisted")
    print("[system] entry=run_project.py")
    print(f"[system] version={known.system}")
    print("[system] mechanics=U-B4.4-frozen")
    print("[system] task_and_execution=U-B4.7-development-candidate")
    print(f"[system] perception={perception_mode}")
    print(f"[system] carry_mode={carry_mode}")
    print("[system] execution_feedback=enabled")

    if known.system == "ub4.7-estimated":
        import main_ub4_7_state_estimation as implementation
        print("[system] base_pose=encoder_imu_absolute_pose_ekf")
        print("[system] evidence_role=conditional_extension_not_formal")
        implementation._configure_state_cli()
        implementation.candidate.main_v2._configure_v2_cli()
        implementation.candidate.frozen_main.main()
        return

    import main_ub4_7 as implementation
    print("[system] base_pose=mujoco_truth_simulation_boundary")
    print("[system] evidence_role=development_candidate_requires_fresh_holdout")
    implementation.main_v2._configure_v2_cli()
    implementation.frozen_main.main()


if __name__ == "__main__":
    main()
