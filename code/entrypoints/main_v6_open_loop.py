"""U-B4.4 task entry point with execution feedback disabled."""
from __future__ import annotations

import main_v6
from nav import KinematicDriver


main_v6.main_v2.frozen_main.KinematicDriver = KinematicDriver


if __name__ == "__main__":
    main_v6.main_v2._configure_v2_cli()
    main_v6.main_v2.frozen_main.main()
