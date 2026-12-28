"""Explicit P1-v5 development entry; frozen R6 defaults remain unchanged."""
import main_ub4_9_p1v5 as implementation


if __name__ == "__main__":
    # Must go through implementation.main() so --query-delay-ms is consumed on
    # the P1v5 path and never reaches frozen R6/v2 parsers. R6 default entry is unchanged.
    implementation.main()
