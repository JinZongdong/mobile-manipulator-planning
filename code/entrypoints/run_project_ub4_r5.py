"""Explicit R5 candidate entry; preserves historical default launchers."""
import main_ub4_9_r5 as implementation


if __name__ == "__main__":
    implementation.main_v2._configure_v2_cli()
    implementation.frozen_main.main()
