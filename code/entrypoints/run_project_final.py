"""Recommended entry for the final paper implementation (U-B4.9-R1)."""
from __future__ import annotations

import sys


def _option_value(arguments, name, default):
    try:
        index = arguments.index(name)
    except ValueError:
        return default
    return arguments[index + 1] if index + 1 < len(arguments) else default


def main() -> None:
    remaining = list(sys.argv[1:])
    perception_mode = (
        "sim_truth_degraded_no_render" if "--no-render" in remaining
        else "fixed_rgb_with_active_reobservation")
    carry_mode = _option_value(remaining, "--carry-mode", "assisted")
    print("[system] entry=run_project_final.py")
    print("[system] paper_method=Proposed U-B4")
    print("[system] release=U-B4.9-R1")
    print("[system] mechanics=U-B4.4-frozen")
    print("[system] task_and_execution=U-B4.9-promoted")
    print(f"[system] perception={perception_mode}")
    print(f"[system] carry_mode={carry_mode}")
    print("[system] execution_feedback=enabled")
    print("[system] base_pose=mujoco_truth_simulation_boundary")

    import main_ub4_9_release as implementation
    implementation.main_v2._configure_v2_cli()
    implementation.frozen_main.main()


if __name__ == "__main__":
    main()

