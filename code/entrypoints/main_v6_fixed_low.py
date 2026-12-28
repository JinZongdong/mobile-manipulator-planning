"""U-B4.4 fixed-low-speed control with execution feedback disabled."""
from __future__ import annotations

import main_v6
from mechanics_v6 import MechanicsProfileV6
from nav import KinematicDriver


_original_fastest = MechanicsProfileV6.fastest_feasible_primitive


def _fixed_low(self, distance_m, delta_yaw_rad, pivot=False,
               speed_scales=None):
    return _original_fastest(
        self, distance_m, delta_yaw_rad, pivot=pivot,
        speed_scales=(0.55,))


MechanicsProfileV6.fastest_feasible_primitive = _fixed_low
main_v6.main_v2.frozen_main.KinematicDriver = KinematicDriver


if __name__ == "__main__":
    main_v6.main_v2._configure_v2_cli()
    main_v6.main_v2.frozen_main.main()
