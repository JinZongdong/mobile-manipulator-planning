"""Independent R3 entry; never silently replaces either frozen release."""
from __future__ import annotations

import sys


def main():
    print("[system] release=U-B4.9-R3; scientific_method=Proposed U-B4")
    print("[system] mechanics=U-B4.4-frozen; safety_thresholds=unchanged")
    print("[system] search=same_bounded_work_with_exact_leaf_caches")
    print("[system] perception=" + (
        "sim_truth_degraded_no_render" if "--no-render" in sys.argv
        else "fixed_single_RGB_camera_with_bounded_active_reobservation"))
    print("[system] simulation_only; frozen_R1_and_R2_preserved")
    import main_ub4_9_r3 as implementation
    implementation.main_v2._configure_v2_cli()
    implementation.frozen_main.main()


if __name__ == "__main__":
    main()
