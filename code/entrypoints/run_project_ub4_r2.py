"""Explicit launcher for U-B4.9-R2; the old R1 launcher is not changed."""
from __future__ import annotations

import sys


def main():
    print("[system] release=U-B4.9-R2; scientific_method=Proposed U-B4")
    print("[system] mechanics=U-B4.4-frozen; safety_thresholds=unchanged")
    print("[system] task_search=fixed_bounded_work; real_wall_time=telemetry_only")
    print("[system] perception=" + (
        "sim_truth_degraded_no_render" if "--no-render" in sys.argv
        else "fixed_rgb_with_active_reobservation"))
    print("[system] simulation_only; R1_launchers_and_frozen_outputs_preserved")
    import main_ub4_9_r2 as implementation
    implementation.main_v2._configure_v2_cli()
    implementation.frozen_main.main()


if __name__ == "__main__":
    main()
