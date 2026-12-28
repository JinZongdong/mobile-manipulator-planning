"""Integrity and acceptance checks for the frozen independent safety dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib

from independent_safety_dataset import (_prior_signatures, _signature,
                                        _summarize)


ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
PROTOCOL = DATA / "independent_safety_protocol.json"
HASH = DATA / "independent_safety_protocol.sha256"
RESULT = DATA / "independent_safety_dataset.json"
CSV_RESULT = DATA / "independent_safety_dataset.csv"
VALIDATION = DATA / "independent_safety_validation.json"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    protocol_bytes = PROTOCOL.read_bytes()
    digest = hashlib.sha256(protocol_bytes).hexdigest()
    recorded_digest = HASH.read_text(encoding="ascii").strip()
    protocol = json.loads(protocol_bytes.decode("utf-8"))
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    rows = result["rows"]

    require(digest == recorded_digest == result["protocol_sha256"],
            "protocol hash does not match protocol, sidecar, and result")
    require(protocol["outcomes_observed_before_freeze"] is False,
            "protocol was not frozen before outcomes")
    require(len(protocol["cases"]) == len(rows) == 120,
            "protocol/result must contain exactly 120 cases")
    require([case["name"] for case in protocol["cases"]] ==
            [row["case"] for row in rows], "case order mismatch")
    require(len({_signature(case) for case in protocol["cases"]}) == len(rows),
            "duplicate holdout parameter signature")
    prior, _ = _prior_signatures()
    overlaps = [_signature(case) for case in protocol["cases"]
                if _signature(case) in prior]
    require(not overlaps, "holdout overlaps prior calibration/development signatures")

    recomputed = _summarize(rows, protocol)
    require(recomputed == result["summary"], "stored summary is not reproducible")
    require(recomputed["passed"], "independent dataset acceptance checks failed")
    require(recomputed["nominal_measured_safe_count"] >= 20,
            "not enough safe cases")
    require(recomputed["nominal_measured_unsafe_count"] >= 35,
            "not enough unsafe cases for the frozen CI rule")
    require(set(row["primitive"] for row in rows) == {"straight", "curve", "pivot"},
            "primitive coverage incomplete")
    require(any(row["turn_radius_m"] is not None for row in rows),
            "turn-radius dimension missing")

    numerical = {
        prefix: sum(bool(row[f"{prefix}_numerical_instability"]) for row in rows)
        for prefix in ("nominal", "fixed_low", "ub4")
    }
    for prefix in numerical:
        require(all(not row[f"{prefix}_measured_safe"]
                    for row in rows if row[f"{prefix}_numerical_instability"]),
                f"{prefix} numerical failures were not retained as unsafe")

    with CSV_RESULT.open("r", encoding="utf-8-sig", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    require(len(csv_rows) == len(rows), "CSV row count does not match JSON")

    report = {
        "passed": True,
        "protocol_sha256": digest,
        "case_count": len(rows),
        "safe_count": recomputed["nominal_measured_safe_count"],
        "unsafe_count": recomputed["nominal_measured_unsafe_count"],
        "nominal_numerical_instability_count": numerical["nominal"],
        "fixed_low_numerical_instability_count": numerical["fixed_low"],
        "ub4_numerical_instability_count": numerical["ub4"],
        "nominal_b4_false_safe_count": recomputed["methods"]["nominal_b4"][
            "false_safe_count"],
        "fixed_low_unsafe_execution_count": recomputed["methods"]["fixed_low"][
            "false_safe_count"],
        "ub4_search_false_safe_count": recomputed["methods"]["ub4_search"][
            "false_safe_count"],
        "ub4_recovered_safe_actions": recomputed["ub4_search"][
            "recovered_from_nominal_ub4_rejection_count"],
        "ub4_mean_selected_scale": recomputed["ub4_search"]["mean_selected_scale"],
        "ub4_load_coverage": recomputed["ub4_search"][
            "load_lower_bound_coverage"],
        "ub4_slip_coverage": recomputed["ub4_search"][
            "slip_upper_bound_coverage"],
    }
    VALIDATION.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
