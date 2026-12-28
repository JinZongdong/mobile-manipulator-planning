"""Read only closed B412 pilots using B's own validator and preserved410 pins."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import zipfile

import audit_final406_fixed16_r6 as shared

WORKSPACE = Path(__file__).resolve().parent
ROOT = WORKSPACE / "output/r6_departure_next/source"
BASE = ROOT / "output/research/ub4_r6/development/departure_three412_v1"
OUTPUT = WORKSPACE / "output/research/ub4_r6/diagnostics/departure_three412_independent_audit_v1.json"
PROTOCOL_SHA = "a8f1fc74913e2d3b7267fd883a0f17bcee732804c5e8d9e15620ac1b3aa3a99e"
PLAN_SHA = "10969165da2bd503c7dd5f1be9957385564f10090c8528c7e5215985258893a1"
BUNDLE_SHA = "7f88ee9d149bf694f3834b2b43d8b780185acd929c01fd87a39bc252d497a72c"
GRAPH_SHA = "5ffa8de653a4f580cdf12aa8b94e0de4f072ac7ddf391f3f5e32b6ba3406c5af"
VALIDATOR_SHA = "42d6b6ec20672f08e3370eea4c03b3c66e53e0195c9602e7122b4200a2fee033"
MAIN_SHA = "2ab915e59fa37bdb8d55f6051a68ba7e585e4cae42a7d6a775c2c1b12814e6b9"
HELPER_SHA = "1c7c87ed80de26b0355d6a707b3d1b0ff13a320c882bdc122d4d71f020a4dde8"
ROOT410_PROTOCOL = WORKSPACE / "output/research/ub4_r6/development/final410_fixed16_v1/protocol.json"
ROOT410_PROTOCOL_SHA = "791a24c7e9d0bc52a7105560422bbd9f0d07d7c303124fa15a7b75a8bfca3d3c"
ROOT410_AUDIT = WORKSPACE / "output/research/ub4_r6/diagnostics/final410_fixed16_independent_audit_v1.json"
ROOT410_AUDIT_SHA = "355606b7f48565adf3f59e50a51de5f7f0c6afd844248adc4cdc54b105332c3b"


def compact_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_identity(protocol):
    actual = {name: shared.sha(ROOT / name) for name in protocol["source_sha256"]}
    original = shared.read(ROOT / "output/research/ub4_r5/paired_holdout/protocol.json")["source_sha256"]
    root_pins = shared.read(ROOT410_PROTOCOL)["source_sha256"]
    checks = {"current_B412_bytes": actual == protocol["source_sha256"] and len(actual) == 412,
        "current_B412_compact_source_graph": compact_digest(actual) == GRAPH_SHA,
        "B_original339_subset_bytes": len(original) == 339 and all(actual.get(k) == v for k, v in original.items()),
        "B_original339_protocol_bytes": shared.sha(ROOT / "output/research/ub4_r5/paired_holdout/protocol.json") == shared.OLD_SHA,
        "preserved_ROOT410_protocol_bytes": shared.sha(ROOT410_PROTOCOL) == ROOT410_PROTOCOL_SHA,
        "preserved_ROOT410_source_archive_bytes": shared.sha(ROOT410_PROTOCOL.parent / "source_bundle.zip") == "4a6b32e1616ea8c40959d08121e9e429dc7956d30bc2e48c3f70fe9466cbe811",
        "preserved_ROOT410_all410_current_bytes": len(root_pins) == 410 and all(shared.sha(WORKSPACE / name) == value for name, value in root_pins.items()),
        "preserved_ROOT410_audit_bytes": shared.sha(ROOT410_AUDIT) == ROOT410_AUDIT_SHA,
        "reviewed_B_main_validator_and_helper": actual.get("main_ub4_9_r6.py") == MAIN_SHA
            and actual.get("validation_ub4_r6.py") == VALIDATOR_SHA and actual.get("departure_readiness_r6.py") == HELPER_SHA}
    return checks, shared.digest(actual)


def imported_runtime_origins():
    names = ("validation_ub4_r6", "validation_ub4_r5", "validation_ub4_r4", "nav", "sim", "control",
             "mechanics_v6", "main_ub4_9_r6", "departure_readiness_r6", "manipulation_guard_r6")
    result = {}
    for name in names:
        module = sys.modules.get(name)
        if module is None:
            continue
        filename = Path(module.__file__).resolve()
        result[name] = {"path": str(filename), "inside_B_source": filename.is_relative_to(ROOT)}
    return result


def departure_evidence(raw):
    summary = raw.get("ub4_r6_departure_readiness")
    if not isinstance(summary, dict):
        return {"reported": False, "pending": None, "reported_missing_not_assumed_ready": True}
    events = summary.get("events")
    events = events if isinstance(events, list) else []
    parking = []
    for event in raw.get("ub4_r6_parking_recovery", []):
        if event.get("event") != "same_drop_new_parking_replan":
            continue
        row = {key: event.get(key) for key in ("event", "target_color", "drop_xy_m", "parking_xy_m", "parking_yaw_rad",
            "started_time_s", "finished_time_s", "route_executed", "postcondition_verified", "drop_point_changed",
            "transport_posture_before_route_verified", "selected_fixed_transport", "transport_error_before_route_m", "transport_pose_tolerance_m")}
        for key in ("geometry", "actual_stopping_geometry"):
            value = event.get(key)
            row[key] = None if not isinstance(value, dict) else {k: value.get(k) for k in
                ("passed", "reason", "minimum_gap_m", "low_tool_z_m", "sample_count")}
        row["actual_departure_navigation_clearance"] = event.get("actual_departure_navigation_clearance")
        parking.append(row)
    return {"reported": True, "event_counts": dict(Counter(event.get("event", "unknown") for event in events)),
        "ordered_original_events": events, "pending": summary.get("postrelease_navigation_pending"),
        "pending_key_present": "postrelease_navigation_pending" in summary,
        "observation_operations": summary.get("observation_operations"),
        "actual_additional_RGB_render_count": summary.get("actual_additional_RGB_render_count"),
        "unknown_render_count_not_imputed_zero": True,
        "same_drop_reparking": parking,
        "forecast_is_a_prediction_not_actual_landed_observation": True,
        "actual_carry_off_receipt_is_registration_removal_not_physical_open_or_support": True}


def write(protocol, initial, rows, complete, final=None):
    result = {"role": "independent_B412_closed_three_pilots_readonly_audit_not_qualification",
        "updated_at_UTC": datetime.now(timezone.utc).isoformat(), "B_source_root": str(ROOT),
        "protocol_sha256": PROTOCOL_SHA, "plan_sha256": PLAN_SHA, "source_bundle_sha256": BUNDLE_SHA,
        "source_file_count": 412, "compact_source_graph_sha256": GRAPH_SHA,
        "preserved_ROOT410_audit_sha256": ROOT410_AUDIT_SHA,
        "audit_source_sha256": shared.sha(__file__), "initial_identity_checks": initial,
        "complete": complete, "completed_case_count": len(rows), "registered_case_count": len(protocol["cases"]),
        "audit_evidence_integrity_passed": all(initial.values()) and all(row["evidence_integrity_passed"] is True for row in rows)
            and (not complete or all((final or {}).values())),
        "all_three_pilots_originally_qualified": None if not complete else len(rows) == 3 and all(row["original_native_qualified"] is True for row in rows),
        "rows": rows, "final_checks": final, "originals_modified": False, "Env_or_physics_created_by_auditor": 0,
        "new_test_or_external_reproduction_claimed": False, "promotion_claimed": False}
    shared.save(OUTPUT, result)
    return result


def main():
    if OUTPUT.exists():
        raise ValueError("Preserve the existing audit, choose a new version")
    if shared.sha(WORKSPACE / "audit_final406_fixed16_r6.py") != "9969ee3a1c745cb0407fdefd10269ea419c24c9156b02f67c92d0d43183c6338":
        raise ValueError("The reviewed unbound evidence-auditor helper changed")
    protocol, plan = shared.read(BASE / "protocol.json"), shared.read(BASE / "plan.json")
    checks = {"B_protocol_bytes": shared.sha(BASE / "protocol.json") == PROTOCOL_SHA
            == (BASE / "protocol.sha256").read_text(encoding="ascii").strip(),
        "B_plan_bytes": shared.sha(BASE / "plan.json") == PLAN_SHA,
        "registered_three_pilot_specs": protocol["cases"] == plan["cases"]
            and [item["seed"] for item in plan["cases"]] == [1759251300, 1074831930, 1456770024]
            and [item["mode"] for item in plan["cases"]] == ["rgb_physical", "truth_assisted", "truth_assisted"]
            and all(item["implementation"] == "r3" and item["single"] is False for item in plan["cases"]),
        "B_observed_dataset_role_and_original_budget": plan["role"] == protocol["dataset_role"] == "observed_development_regression_not_new_test"
            and plan["reference_protocol_sha256"] == PROTOCOL_SHA
            and plan["wall_budget_s_per_case"] == plan["native_timeout_s_per_case"] == 1800.,
        "B_source_bundle_bytes": shared.sha(BASE / "source_bundle.zip") == BUNDLE_SHA == protocol["source_bundle_sha256"]}
    with zipfile.ZipFile(BASE / "source_bundle.zip") as archive:
        names = archive.namelist()
        checks["B_archive_exact412_members_and_bytes"] = len(names) == len(set(names)) == 412 and set(names) == set(protocol["source_sha256"]) \
            and all(hashlib.sha256(archive.read(name)).hexdigest() == value for name, value in protocol["source_sha256"].items())
    checks.update(source_identity(protocol)[0])
    if not all(checks.values()):
        raise ValueError("Initial B/ROOT410 preserved input checks failed: " + repr(checks))
    # Import B's validator in this independent process; never Root410's.
    sys.path = [str(ROOT)] + [entry for entry in sys.path if entry and Path(entry).resolve() != WORKSPACE]
    v = importlib.import_module("validation_ub4_r6")
    checks["B_validator_actual_file_and_ROOT"] = Path(v.__file__).resolve() == ROOT / "validation_ub4_r6.py" and v.ROOT == ROOT
    v.configure_private_helpers(plan["role"])
    checks["B_validator_complete_source_snapshot"] = v.source_snapshot() == protocol["source_sha256"]
    checks["B_supervisor_source_chain"] = v.supervisor_source_hashes() == plan["guard_source_sha256"]
    checks["no_ROOT410_runtime_import_origin"] = all(item["inside_B_source"] for item in imported_runtime_origins().values())
    if not all(checks.values()):
        raise ValueError("B validator isolation checks failed: " + repr(checks))
    shared.ROOT, shared.BASE, shared.OLD = ROOT, BASE, ROOT / "output/research/ub4_r5/paired_holdout/protocol.json"
    shared.PROTOCOL_SHA, shared.PLAN_SHA = PROTOCOL_SHA, PLAN_SHA
    shared.source_identity = source_identity
    parent_audit = shared.read(ROOT410_AUDIT)
    rows, sealed_digests = [], []
    while True:
        progress = shared.read(BASE / "progress.json")
        if progress["plan_sha256"] != PLAN_SHA:
            raise ValueError("B pilot progress plan changed")
        sealed = progress.get("rows", [])
        if len(sealed) < len(rows) or [shared.digest(row) for row in sealed[:len(rows)]] != sealed_digests:
            raise ValueError("Previously sealed B pilot rows changed")
        for index in range(len(rows), len(sealed)):
            row = shared.audit_row(index, sealed[index], protocol, plan, v)
            row["evidence_binding_checks"] = {key.replace("406", "B412"): value for key, value in row["evidence_binding_checks"].items()}
            row["B412_source_digest"] = row.pop("source406_digest")
            raw = shared.read(BASE / "cases" / (row["spec"]["label"] + ".json")) if row["raw_report_present"] else None
            row["B_imported_runtime_origins"] = imported_runtime_origins()
            row["evidence_binding_checks"]["no_ROOT410_runtime_import_origin_after_report_checks"] = all(item["inside_B_source"] for item in row["B_imported_runtime_origins"].values())
            row["evidence_integrity_passed"] = row["evidence_integrity_passed"] is True and row["evidence_binding_checks"]["no_ROOT410_runtime_import_origin_after_report_checks"]
            row["departure_readiness_evidence"] = None if raw is None else departure_evidence(raw)
            row["original_probe_evidence"] = None if raw is None else raw.get("ub4_r6_original_probes")
            row["held_translation_and_rotation_drift"] = None if raw is None else {key: raw.get("summary", {}).get(key) for key in
                ("max_payload_relative_translation_drift_m", "max_payload_relative_rotation_drift_deg")}
            prior = next(item for item in parent_audit["rows"] if item["spec"]["seed"] == row["spec"]["seed"])
            prior_raw_path = ROOT410_PROTOCOL.parent / "cases" / (prior["spec"]["label"] + ".json")
            row["evidence_binding_checks"]["preserved_ROOT410_selected_raw_bytes"] = shared.sha(prior_raw_path) == prior["artifact_sha256"]["raw"]
            row["evidence_integrity_passed"] = row["evidence_integrity_passed"] is True and row["evidence_binding_checks"]["preserved_ROOT410_selected_raw_bytes"]
            row["preserved_ROOT410_comparison"] = {"label": prior["spec"]["label"], "raw_sha256": prior["artifact_sha256"]["raw"],
                "qualified": prior["original_native_qualified"], "metrics": prior["original_metrics"], "trials": prior["trials"],
                "original_failure_not_reclassified": True, "cross_version_physics_equality_required": False}
            rows.append(row); sealed_digests.append(shared.digest(sealed[index])); write(protocol, checks, rows, False)
            evidence = row["departure_readiness_evidence"]
            print(json.dumps({"closed_case": index + 1, "label": row["spec"]["label"], "binding": row["evidence_integrity_passed"],
                "native_qualified": row["original_native_qualified"], "metrics": row["original_metrics"], "trials": row["trials"],
                "failed_checks": row["failed_report_checks"], "departure_event_counts": None if evidence is None else evidence.get("event_counts"),
                "postrelease_pending": None if evidence is None else evidence.get("pending"),
                "same_drop_reparking_count": None if evidence is None else len(evidence.get("same_drop_reparking", []))}, ensure_ascii=False), flush=True)
        if progress.get("complete") is True and (BASE / "summary.json").is_file():
            summary = shared.read(BASE / "summary.json")
            recomputed = v.aggregate(protocol, summary["rows"], {"passed": all(checks.values())}, summary["keep_awake"])
            final = {"all_three_sealed_in_registered_order": len(rows) == 3 and [row["spec"] for row in sealed] == plan["cases"],
                "same_final_rows_plan_and_original_aggregate": summary["complete"] is True and summary["rows"] == sealed
                    and summary["plan_sha256"] == PLAN_SHA and all(summary.get(key) == value for key, value in recomputed.items()),
                "B412_original339_and_ROOT410_final_bytes": all(source_identity(protocol)[0].values()),
                "B_protocol_plan_archive_final_pins": shared.sha(BASE / "protocol.json") == PROTOCOL_SHA
                    and shared.sha(BASE / "plan.json") == PLAN_SHA and shared.sha(BASE / "source_bundle.zip") == BUNDLE_SHA,
                "B_runtime_import_origins_remain_B": all(item["inside_B_source"] for item in imported_runtime_origins().values())}
            result = write(protocol, checks, rows, True, final)
            print(json.dumps({"complete": True, "audit_integrity": result["audit_evidence_integrity_passed"],
                "all_three_originally_qualified": result["all_three_pilots_originally_qualified"], "audit_sha256": shared.sha(OUTPUT)}), flush=True)
            return 0 if result["audit_evidence_integrity_passed"] else 1
        time.sleep(30.)


if __name__ == "__main__":
    raise SystemExit(main())
