"""Explicit R4 candidate launcher. Does not alter historical defaults."""
import main_ub4_9_r4 as implementation


if __name__ == "__main__":
    implementation.main_v2._configure_v2_cli()
    implementation.frozen_main.main()
