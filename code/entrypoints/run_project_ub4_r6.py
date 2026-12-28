"""Explicit R6 development entry; historical defaults remain unchanged."""
import main_ub4_9_r6 as implementation


if __name__ == "__main__":
    implementation.main_v2._configure_v2_cli()
    implementation.frozen_main.main()
