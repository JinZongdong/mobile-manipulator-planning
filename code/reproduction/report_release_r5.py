"""Summarize existing R5 evidence into NEW files; never run or alter a test.

The amended twelve-case development denominator stays fixed. Earlier rejected
preflights, all registered failures and isolated-package smoke scope remain
separate. This postprocessing utility is not part of frozen robot execution.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import package_release_r5 as publisher
import audit_runtime_budget_r5 as runtime_audit
import report_release_r4 as prior_report
import summarize_release_acceptance as common
import validation_ub4_r5 as validation

ROOT = Path(__file__).resolve().parent
BASE = "output/research/ub4_r5"
PLAN = f"{BASE}/development/development_plan.json"
AMENDMENT = f"{BASE}/development/development_amendment_v2.json"
PLAN_SHA256 = "1ac3f2f4d2ecef96b54fedaf1d9a2a57828c59718a0844b0842b8c33da71ddfd"
DEFAULT_COMPONENTS = tuple(f"{BASE}/components/{name}_final.json" for name in
    ("navigation", "exit_execution", "integration", "runner", "publication", "launcher"))
DEFAULT_COMPONENTS += (f"{BASE}/components/publication_controlled_v2_final.json",)
DEFAULT_COMPONENTS += (f"{BASE}/components/publication_warm_bindings_final.json",)
LINKS = ("REPRODUCIBILITY_UB4_R5.md", "external_reproduction_ub4_r5.md", "run_project_ub4_r5.py",
    "run_project_ub4_r5.ps1", "validation_ub4_r5.py", "package_release_r5.py", "reproduce_published_package.py",
    "output/research/bench_validation_plan.md", "output/research/bench_validation_protocol_template.json",
    f"{BASE}/bench_navigation_recovery_addendum.md", f"{BASE}/bench_navigation_recovery_protocol_template.json",
    "output/research/ub4_r4/report_correction_notice_v2.md")


def component(reader, path):
    payload = reader.read(path, optional=True)
    checks = (payload or {}).get("checks")
    if isinstance(checks, dict):
        failed = [name for name, value in checks.items() if value is not True]
        check_count = len(checks)
    elif isinstance(checks, list):
        failed = [str(row.get("name", row.get("case", index))) if isinstance(row, dict) else str(index)
            for index, row in enumerate(checks, 1) if not isinstance(row, dict) or row.get("passed") is not True]
        check_count = len(checks)
    else:
        failed, check_count = ["missing_or_invalid"], 0
    postprocessing = (payload or {}).get("postprocessing_source_sha256")
    source_bound = not isinstance(postprocessing, dict) or (bool(postprocessing) and all(reader.pin(name) == value for name, value in postprocessing.items()))
    return {"path": common.relative(common.path_in_project(path)), "available": payload is not None,
        "passed": (payload or {}).get("passed") is True and check_count > 0 and not failed and source_bound,
        "scope": (payload or {}).get("scope"), "check_count": check_count, "failed_checks": failed,
        "postprocessing_source_snapshot_matches_current_tools": source_bound,
        "not_counted_as_physical_task_or_new_layout": True}


def mechanism_integrity(reader, payload):
    pins = []
    def walk(value):
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                pins.append({"path": value["path"], "matches": reader.pin(value["path"]) == value["sha256"]})
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk((payload or {}).get("inputs", {}))
    status = (payload or {}).get("evidence_status", {})
    checks = {"completed_development_analysis_not_promotion": (payload or {}).get("state") == "completed_development_pass" and
        (payload or {}).get("qualification_or_promotion_claimed") is False,
        "all_declared_source_and_data_inputs_match": bool(pins) and all(row["matches"] for row in pins),
        "all_mechanism_evidence_status_checks_pass": isinstance(status, dict) and bool(status) and all(value is True for value in status.values())}
    return {"passed": all(checks.values()), "checks": checks, "input_pins": pins}


def read_plan(reader, path=PLAN, amendment_path=AMENDMENT):
    plan, amendment = reader.read(path), reader.read(amendment_path)
    plan, amendment = plan or {}, amendment or {}
    cases = plan.get("cases", [])
    overrides = amendment.get("case_label_overrides", {})
    checks = {"original_fixed_plan_sha256": reader.pin(path) == PLAN_SHA256,
        "amendment_binds_original_plan": amendment.get("base_plan") == PLAN and amendment.get("base_plan_sha256") == PLAN_SHA256,
        "fixed_12_cases_36_targets_10_unique_seeds": len(cases) == plan.get("expected_case_count") == 12 and
            plan.get("expected_target_count") == 36 and len({case.get("seed") for case in cases}) == plan.get("unique_seed_count") == 10,
        "single_label_override_only": overrides == {"r5_truth_nav1952525032_v1": "r5_truth_nav1952525032_v2"},
        "seed_mode_delay_hash_settings_not_amended": amendment.get("all_original_seed_mode_delay_and_hash_settings_unchanged") is True and
            amendment.get("no_navigation_mechanics_or_safety_threshold_change") is True,
        "preflight_retained_and_denominator_unchanged": amendment.get("final_qualification_case_count_unchanged") == 12 and
            amendment.get("final_qualification_target_denominator_unchanged") == 36 and
            amendment.get("excluded_preflight_records_retained") == [f"{BASE}/development/r5_truth_nav1952525032_v1.result.json"]}
    specs = [{**case, "label": overrides.get(case["label"], case["label"]), "implementation": "r3", "single": False} for case in cases]
    return {"plan_path": path, "amendment_path": amendment_path, "checks": checks,
        "passed": all(checks.values()), "specs": specs, "original_plan": plan, "amendment": amendment}


def describe_case(reader, spec, directory, *, row=None, generation=None):
    generation = generation or validation
    directory = common.path_in_project(directory)
    label = spec["label"]
    prefix = directory / label
    persisted = reader.read(str(prefix) + ".result.json", optional=True)
    matched = row is None or row == persisted
    row = persisted if row is None else row
    raw = reader.read(str(prefix) + ".json", optional=True, failed_evidence_allowed=True)
    started = reader.read(str(prefix) + ".started.json", optional=True)
    initial = (started or {}).get("source_sha256", {})
    current_mismatches = [name for name, digest in initial.items() if reader.pin(name) != digest]
    item = {"label": label, "spec": spec, "expected_targets": 3, "result": row,
        "result_path": common.relative(Path(str(prefix) + ".result.json")),
        "report_path": common.relative(Path(str(prefix) + ".json")), "status": "not_completed",
        "qualification_passed": False, "task_complete": False, "observed_successes": None,
        "started_evidence_present": started is not None,
        "source_provenance": {"internally_unchanged_during_run": (row or {}).get("source_unchanged"),
            "startup_source_count": len(initial), "startup_source_map_sha256": common.digest(initial) if initial else None,
            "current_recomputed_checks_do_not_override_recorded_original_checks": True,
            "current_source_differs_from_startup": bool(current_mismatches) if initial else None,
            "current_source_mismatches": current_mismatches,
            "historical_run_not_rebound_to_current_sources": True}}
    if row is None:
        return item
    checks = {"aggregate_equals_persisted_result": matched, "exact_requested_spec": row.get("spec") == spec,
        "bound_raw_report_bytes": raw is not None and reader.pin(str(prefix) + ".json") == row.get("report_sha256"),
        "bound_log_bytes": bool(row.get("log_sha256")) and reader.pin(str(prefix) + ".log") == row.get("log_sha256"),
        "recorded_process_qualification": row.get("returncode") == 0 and row.get("timed_out") is False and
            row.get("source_unchanged") is True and row.get("cleanup_unconfirmed") is False and
            row.get("report_processing_valid") is True and bool(row.get("checks")) and
            all(value is True for value in row["checks"].values())}
    if row.get("handshake_sha256"):
        checks["bound_handshake_bytes"] = reader.pin(str(prefix) + ".handshake.json") == row["handshake_sha256"]
    if raw is not None:
        summary = raw.get("summary", {})
        checks.update({"row_summary_matches_raw": row.get("summary") == summary,
            "recorded_semantic_digest_matches_raw": row.get("semantic_sha256") == common.digest(generation.semantic_payload(raw)),
            "recorded_common_digest_matches_raw": row.get("decision_physics_sha256") == common.digest(generation.decision_physics_payload(raw)),
            "current_report_contract_passes": all(generation.report_checks(raw, spec["mode"], 3, spec["implementation"]).values())})
        item.update(prior_report.raw_details(raw))
        nav, execution = raw.get("ub4_r5_navigation_recovery", {}), raw.get("planning", {}).get("refined_exit_execution", {})
        item.update({"task_complete": summary.get("successes") == summary.get("trials") == 3,
            "observed_successes": summary.get("successes"), "worker_total_wall_s": row.get("wall_s"),
            "semantic_sha256": common.digest(validation.semantic_payload(raw)),
            "decision_physics_sha256": common.digest(validation.decision_physics_payload(raw)),
            "navigation_counts": {key: nav.get(key) for key in ("fallback_invoked_count", "geometry_candidate_returned_count", "input_rejection_count")},
            "protected_execution_counts": {key: execution.get(key) for key in ("checkpoint_count", "verified_exit_count", "terminal_bridge_abort_latched")},
            "protected_execution_events": execution.get("events", []),
            "all_navigation_events_preserved_in_raw": True,
            "recorded_failed_report_checks": [key for key, value in row.get("checks", {}).items() if value is not True]})
    item["evidence_checks"] = checks
    item["qualification_passed"] = row.get("passed") is True and all(checks.values())
    item["status"] = "qualified" if item["qualification_passed"] else "recorded_not_qualified"
    return item


def compare(first, second, *, full=False):
    key = "semantic_sha256" if full else "decision_physics_sha256"
    a, b = (item.get("metrics", {}).get("task_planning_wall_time_s") for item in (first, second))
    return {"first": first["label"], "second": second["label"], "both_qualified": first["qualification_passed"] and second["qualification_passed"],
        "comparison": "full_recorded_semantics_without_wall_clock" if full else "common_R4_R5_decisions_work_and_physics",
        "equal": bool(first.get(key)) and first.get(key) == second.get(key), "first_digest": first.get(key), "second_digest": second.get(key),
        "first_planning_wall_s": a, "second_planning_wall_s": b,
        "descriptive_planning_ratio": b / a if common.numeric(a) and a > 0 and common.numeric(b) else None,
        "not_a_per_step_all_state_bitwise_claim": True, "cold_layout_worker_wall_not_used_as_search_speedup": True}


def previous_formal(reader):
    r3 = prior_report.prior_R3(reader)
    summary = reader.read(validation.R4_PROTOCOL.parent / "summary.json") or {}
    checks = {"original_R4_strict_failure_preserved": summary.get("passed") is False,
        "original_R4_11_of_12_35_of_36": summary.get("R4_complete_layouts") == 11 and sum((row.get("summary") or {}).get("successes", 0)
            for row in summary.get("cases", []) if row.get("spec", {}).get("implementation") == "r3") == 35,
        "original_R2_9_of_12_31_of_36": summary.get("R2_complete_layouts") == 9 and sum((row.get("summary") or {}).get("successes", 0)
            for row in summary.get("cases", []) if row.get("spec", {}).get("implementation") == "r2") == 31,
        "complete_R1_R2_R3_R4_frozen_identity_preserved": validation.preserved_R4_identity()["passed"]}
    return {"R3": r3, "R4": {"summary_path": common.relative(validation.R4_PROTOCOL.parent / "summary.json"),
        "checks": checks, "identity_and_outcomes_preserved": all(checks.values()), "strict_passed": summary.get("passed"),
        "R4_complete_layouts": summary.get("R4_complete_layouts"), "R2_complete_layouts": summary.get("R2_complete_layouts"),
        "R4_completed_objects": 35 if checks["original_R4_11_of_12_35_of_36"] else None,
        "R2_completed_objects": 31 if checks["original_R2_9_of_12_31_of_36"] else None,
        "recorded_failed_checks": [key for key, value in summary.get("checks", {}).items() if value is not True],
        "post_archive_R4_report_provenance": "The R4 audit pins its historical orchestrator bytes, retained in the immutable R4 ZIP and isolated source. The current workspace reproducer was later extended for R5; do not claim all 223 historical summary inputs still match current workspace bytes.",
        "reclassified_as_new_R5_test": False}}


def formal(reader, protocol_path):
    path = common.path_in_project(protocol_path)
    protocol = reader.read(path, optional=True)
    if protocol is None:
        return {"status": "not_registered_or_missing", "passed": False, "evidence_complete": False,
            "protocol": common.relative(path), "planned_cases": 24, "planned_layouts_per_method": 12, "cases": []}
    summary = reader.read(path.parent / "summary.json", optional=True)
    progress = reader.read(path.parent / "progress.json", optional=True)
    rows = (summary or {}).get("cases", (progress or {}).get("rows", []))
    by_label = {row["spec"]["label"]: row for row in rows}
    cases = [describe_case(reader, spec, path.parent / "cases", row=by_label.get(spec["label"])) for spec in protocol["cases"]]
    identity = validation.verify(path)
    checks = {"fixed_sources_protocol_and_all_parents": identity["passed"],
        "all_registered_cases_recorded": len(rows) == len(protocol["cases"]), "progress_complete": (progress or {}).get("complete") is True,
        "original_role_preserved": (summary or {}).get("role") == (progress or {}).get("role") == protocol.get("role"),
        "summary_bound_to_protocol": (summary or {}).get("reference_protocol_sha256") == reader.pin(path)}
    error = None
    if summary is not None and checks["progress_complete"]:
        try:
            publisher.registered_evidence_bindings(common.relative(path), lambda name: reader.read(name), lambda name: reader.pin(name),
                lambda name: common.path_in_project(name).is_file())
            checks["complete_formal_graph_valid"] = True
        except (ValueError, KeyError, TypeError, OSError) as exc:
            checks["complete_formal_graph_valid"], error = False, str(exc)
    else:
        checks["complete_formal_graph_valid"] = False
    sealed, seal_error = None, None
    if summary is None and (progress or {}).get("complete") is False and common.path_in_project(publisher.INTERRUPTION_LEDGER).is_file():
        try:
            names = [file.relative_to(ROOT).as_posix() for file in path.parent.rglob("*") if file.is_file()]
            sealed = publisher.interrupted_original_bindings(common.relative(path), publisher.INTERRUPTION_LEDGER,
                lambda name: reader.read(name), lambda name: reader.pin(name),
                lambda name: common.path_in_project(name).is_file(), names)
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
            seal_error = str(exc)
    complete = all(checks.values())
    passed = complete and summary.get("passed") is True
    return {"status": "completed_strict_passed" if passed else "completed_strict_failed" if complete else
            "sealed_interrupted_original_not_completed" if sealed else "not_completed_or_identity_failed",
        "passed": passed, "evidence_complete": complete, "protocol": common.relative(path), "checks": checks, "graph_error": error,
        "evidence_accounted": complete or sealed is not None, "sealed_interruption": sealed, "interruption_binding_error": seal_error,
        "original_summary": common.relative(path.parent / "summary.json"), "recorded_aggregate_passed": (summary or {}).get("passed"),
        "recorded_aggregate_checks": (summary or {}).get("checks"),
        "recorded_failed_aggregate_checks": [key for key, value in (summary or {}).get("checks", {}).items() if value is not True],
        "recorded_paired_layouts": (summary or {}).get("paired_layouts"),
        "R4": common.counts([case for case in cases if case["spec"]["implementation"] == "r2"]),
        "R5": common.counts([case for case in cases if case["spec"]["implementation"] == "r3"]), "cases": cases}


def package_smoke(reader, path, protocol_path):
    audit = reader.read(path, optional=True) if path else None
    isolated = (audit or {}).get("isolated_source")
    manifest_path = Path(isolated) / "PACKAGE_MANIFEST.json" if isolated else None
    manifest = reader.read(manifest_path, optional=True) if manifest_path else None
    digest = reader.pin(protocol_path)
    protocol = reader.read(protocol_path, optional=True) or {}
    selected = [next((spec for spec in protocol.get("cases", []) if spec.get("implementation") == "r3" and spec.get("mode") == mode and spec.get("single") is False), None)
        for mode in ("truth_assisted", "rgb_physical")]
    rows = (audit or {}).get("subset_summary", {}).get("rows", [])
    subset = (audit or {}).get("subset_summary", {})
    outer_rows = subset.get("outer_rows", [])
    strict_timing = subset.get("strict_timing_checks", {})
    awake = subset.get("keep_awake", {})
    checks = {"completed_R5_audit": (audit or {}).get("stage") == "completed" and (audit or {}).get("passed") is True and (audit or {}).get("release") == "U-B4.9-R5",
        "offline_new_dependencies_without_site_copy": (audit or {}).get("network_dependency_installation") is False and (audit or {}).get("copied_installed_site_packages") is False,
        "exactly_two_full_three_target_candidate_cases": len(rows) == 2 and {row.get("spec", {}).get("mode") for row in rows} == {"truth_assisted", "rgb_physical"} and
            all(row.get("spec", {}).get("single") is False and row.get("spec", {}).get("implementation") == "r3" and row.get("task_complete") is True and row.get("passed") is True for row in rows),
        "selection_is_exact_first_registered_candidate_of_each_mode": all(spec is not None for spec in selected) and
            (audit or {}).get("selected_cases") == selected and [row.get("spec") for row in rows] == selected,
        "explicit_subset_not_external_or_full_protocol": (audit or {}).get("full_protocol_replayed") is False and (audit or {}).get("external_independent_reproduction_completed") is False,
        "manifest_actual_R5_mapping": (manifest or {}).get("release") == "U-B4.9-R5" and (manifest or {}).get("validation_runner_source") == "validation_ub4_r5.py" and (manifest or {}).get("implementation_mapping") == validation.IMPLEMENTATION_MAPPING,
        "archive_manifest_protocol_cross_binding": bool(digest) and (manifest or {}).get("qualification_protocol_sha256") == digest and (audit or {}).get("reference_protocol_sha256") == digest and (audit or {}).get("subset_summary", {}).get("reference_protocol_sha256") == digest,
        "audited_archive_bytes_unchanged": bool((audit or {}).get("archive")) and reader.pin(audit["archive"]) == audit.get("archive_sha256"),
        "both_clean_cases_have_strict_outer_wall_and_supervision": len(outer_rows) == len(rows) == 2 and
            [row.get("spec") for row in outer_rows] == [row.get("spec") for row in rows] and
            all(row.get("strict_wall_passed") is True and row.get("supervision_passed") is True and row.get("passed") is True for row in outer_rows),
        "clean_timing_scope_and_finally_clear_acknowledged": subset.get("schema_version") == 2 and
            isinstance(strict_timing, dict) and bool(strict_timing) and all(value is True for value in strict_timing.values()) and
            awake.get("request_succeeded") is True and awake.get("clear_succeeded") is True and awake.get("same_thread_clear") is True}
    smoke_plan_path = Path(isolated) / subset["smoke_plan"] if isolated and subset.get("smoke_plan") else None
    checks["clean_smoke_plan_bytes_bound"] = bool(smoke_plan_path) and reader.pin(smoke_plan_path) == subset.get("smoke_plan_sha256")
    for index, outer in enumerate(outer_rows):
        if not smoke_plan_path:
            continue
        prefix = smoke_plan_path.parent / "outer" / (outer.get("spec", {}).get("label", "MISSING") + ".outer.result.json")
        record = reader.read(prefix, optional=True)
        checks["clean_outer_record_" + str(index + 1) + "_matches_audit"] = record == outer
    completed_attempt = ((audit or {}).get("stage") in {"completed", "completed_with_failures"} and
        (audit or {}).get("subset_summary", {}).get("complete") is True and len(rows) == 2)
    return {"status": "completed" if all(checks.values()) else "completed_with_failures" if completed_attempt else "not_completed" if audit is None else "not_completed_or_failed", "passed": all(checks.values()),
        "both_fixed_cases_recorded_even_if_not_qualified": completed_attempt,
        "path": common.relative(common.path_in_project(path)) if path else None, "checks": checks, "audit": audit,
        "package_manifest_path": common.relative(manifest_path) if manifest_path else None,
        "full_protocol_replayed": False, "external_independent_reproduction_completed": False}


def runtime_budget_evidence(reader, path, protocol_path, formal_data):
    saved = reader.read(path, optional=True)
    protocol = reader.read(protocol_path, optional=True) or {}
    rows = [{"label": case["label"], "implementation": case["spec"]["implementation"],
        **runtime_audit.case_wall_check(case.get("result"), protocol.get("timeout_s_per_case"))} for case in formal_data.get("cases", [])]
    registered = len(protocol.get("cases", []))
    candidate = [row for row in rows if row["implementation"] == "r3"]
    expected_candidate = sum(spec["implementation"] == "r3" for spec in protocol.get("cases", []))
    wall_pass = bool(candidate) and len(candidate) == expected_candidate and all(row["strict_wall_budget_pass"] for row in candidate)
    saved_by_label = {row.get("spec", {}).get("label"): row for row in (saved or {}).get("cases", [])}
    saved_checks = {"audit_present_and_complete_registered_snapshot": saved is not None and saved.get("partial_snapshot") is False and
            saved.get("recorded_case_count") == saved.get("registered_case_count") == registered and registered > 0,
        "audit_binds_original_protocol": bool(protocol) and (saved or {}).get("protocol_sha256") == reader.pin(protocol_path),
        "audit_wall_rows_equal_preserved_unadjusted_results": bool(rows) and len(saved_by_label) == len(rows) and all(
            saved_by_label.get(row["label"], {}).get("recorded_wall_s") == row["recorded_wall_s"] and
            saved_by_label.get(row["label"], {}).get("native_passed") == row["native_passed"] and
            saved_by_label.get(row["label"], {}).get("strict_wall_budget_pass") is row["strict_wall_budget_pass"] for row in rows)}
    accounted = bool(formal_data.get("sealed_interruption") and saved is not None and saved.get("partial_snapshot") is True and
        saved.get("registered_case_count") == registered and
        saved.get("recorded_case_count") == sum(case.get("result") is not None for case in formal_data.get("cases", [])) and
        saved_checks["audit_binds_original_protocol"] and saved_checks["audit_wall_rows_equal_preserved_unadjusted_results"])
    return {"path": path, "saved_audit": saved, "evidence_checks": saved_checks, "complete_audit_available": all(saved_checks.values()),
        "interrupted_audit_accounted_available": accounted,
        "interrupted_audit_is_not_a_completed_original24_pass": accounted,
        "candidate_strict_wall_qualification_passed": formal_data.get("evidence_complete") is True and wall_pass,
        "native_formal_qualification_passed": formal_data.get("passed") is True,
        "effective_original_run_qualification_passed": formal_data.get("passed") is True and wall_pass,
        "native_qualification_cannot_waive_wall_failure": True, "sleep_time_subtracted": False,
        "computed_case_checks": rows, "over_budget_labels": [row["label"] for row in rows if row["strict_wall_status"] == "FAIL"],
        "power_event_read_status": (saved or {}).get("system_power_events", {}).get("status", "unknown")}


def controlled_replay_evidence(reader, plan_path):
    path = common.path_in_project(plan_path)
    plan = reader.read(path, optional=True)
    if plan is None:
        return {"status": "not_prepared", "complete": False, "candidate_controlled_qualification_passed": False,
            "path": common.relative(path), "original_run_not_requalified": True, "new_independent_layout_count": 0}
    progress, summary = reader.read(path.parent / "progress.json", optional=True), reader.read(path.parent / "summary.json", optional=True)
    if summary is None:
        return {"status": "prepared_or_running_not_completed", "complete": False, "candidate_controlled_qualification_passed": False,
            "path": common.relative(path), "expected_case_count": 24, "recorded_outer_rows": len((progress or {}).get("rows", [])),
            "original_run_not_requalified": True, "new_independent_layout_count": 0}
    error, valid = None, None
    try:
        version2 = plan.get("schema_version") == 2
        original_directory = common.path_in_project(plan["reference_protocol"]).parent
        names = [file.relative_to(ROOT).as_posix() for file in original_directory.rglob("*") if file.is_file()]
        valid = publisher.controlled_replay_bindings(common.relative(path), lambda name: reader.read(name),
            lambda name: reader.pin(name), lambda name: common.path_in_project(name).is_file(), version2=version2, all_names=names)
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        error = str(exc)
    return {"status": "completed" if valid and valid["complete"] else "stopped_incomplete" if valid else "evidence_binding_failed",
        "complete": bool(valid and valid["complete"]), "path": common.relative(path), "evidence_binding_passed": valid is not None,
        "binding_error": error, "binding": valid,
        "candidate_controlled_qualification_passed": bool(valid and valid["candidate_controlled_qualification_passed"]),
        "all24_native_task_observation_passed": summary.get("passed"),
        "counts": {key: summary.get(key) for key in ("expected_case_count", "completed_case_count", "native_result_count", "native_passed_count",
            "strict_wall_passed_count", "R5_strict_wall_expected_case_count", "R5_strict_wall_passed_count", "supervision_passed_count", "strict_case_passed_count")},
        "all24_observation_checks": summary.get("checks"), "candidate_qualification_checks": summary.get("candidate_controlled_qualification_checks"),
        "keep_awake": summary.get("keep_awake"), "original_run_not_requalified": True,
        "warm_cache_not_cold_start_performance_comparison": True, "new_independent_layout_count": 0,
        "full_warm_replay": plan.get("schema_version") != 2,
        "mixed_cache_binding": summary.get("mixed_cache_binding"),
        "execution_scope": (valid or {}).get("execution_scope"),
        "case_outcomes_and_safety": [{"spec": native.get("spec"), "task_complete": native.get("task_complete"),
            "native_passed": native.get("passed"), "safety_checks_passed": native.get("safety_checks_passed"),
            "failed_native_checks": [key for key, value in (native.get("checks") or {}).items() if value is not True],
            "process_source_unchanged": native.get("source_unchanged"),
            "successes": (native.get("summary") or {}).get("successes"),
            "persistent_contact_loss_event_count": (native.get("summary") or {}).get("persistent_contact_loss_event_count"),
            "max_persistent_contact_loss_s": (native.get("summary") or {}).get("max_persistent_contact_loss_s"),
            "total_persistent_wheel_contact_loss_s": (native.get("summary") or {}).get("total_wheel_contact_loss_s"),
            "raw_contact_transition_count": (native.get("summary") or {}).get("raw_contact_transition_count"),
            "max_wheel_ground_gap_m": (native.get("summary") or {}).get("max_wheel_ground_gap_m"),
            "max_abs_roll_deg": (native.get("summary") or {}).get("max_abs_roll_deg"),
            "max_abs_pitch_deg": (native.get("summary") or {}).get("max_abs_pitch_deg"),
            "max_abs_lateral_slip_proxy_mps": (native.get("summary") or {}).get("max_abs_lateral_slip_proxy_mps"),
            "payload_drop_event_count": (native.get("summary") or {}).get("payload_drop_event_count"),
            "max_predicted_safety_utilization": (native.get("summary") or {}).get("max_predicted_safety_utilization")}
            for native in (summary.get("frozen_native_aggregate") or {}).get("cases", [])],
        "case_time_observations": [{"spec": row.get("spec"), "native_passed": row.get("native_passed"), "supervision_passed": row.get("supervision_passed"),
            "strict_wall_passed": row.get("strict_wall_passed"), "native_wall_s": row.get("native_wall_s"),
            "outer_elapsed_s": row.get("outer_supervision", {}).get("elapsed_s"), "task_planning_wall_time_s": row.get("task_planning_wall_time_s"),
            "cleanup_unconfirmed": row.get("cleanup_unconfirmed")} for row in summary.get("cases", [])]}


def recorded_payload_differences(first, second, *, limit=256):
    differences, total = [], 0
    missing = object()
    def visit(a, b, path):
        nonlocal total
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                visit(a.get(key, missing), b.get(key, missing), path + "/" + str(key).replace("~", "~0").replace("/", "~1"))
        elif isinstance(a, list) and isinstance(b, list):
            for index in range(max(len(a), len(b))):
                visit(a[index] if index < len(a) else missing, b[index] if index < len(b) else missing, path + "/" + str(index))
        elif (a is missing or b is missing or type(a) is not type(b) or a != b or
                (isinstance(a, float) and isinstance(b, float) and json.dumps(a) != json.dumps(b))):
            total += 1
            if len(differences) < limit:
                differences.append({"path": path or "/", "original_present": a is not missing, "controlled_present": b is not missing,
                    "original": None if a is missing else a, "controlled": None if b is missing else b})
    visit(first, second, "")
    return {"equal": total == 0, "difference_count": total, "differences": differences, "truncated": total > limit}


def original_controlled_comparison(reader, formal_data, controlled_plan_path, controlled):
    """Record every full-payload difference; cache metadata is not deleted."""
    plan = reader.read(controlled_plan_path, optional=True) or {}
    root = common.path_in_project(controlled_plan_path).parent
    summary = reader.read(root / "summary.json", optional=True) or {}
    new_rows = {row.get("spec", {}).get("label"): row for row in (summary.get("frozen_native_aggregate") or {}).get("cases", [])}
    results = []
    for original in formal_data.get("cases", []):
        old = original.get("result")
        if old is None:
            continue
        label = original["label"]
        new = new_rows.get(label)
        if new is None:
            continue
        raw_old = reader.read(original["report_path"], optional=True)
        raw_new_path = root / "cases" / (label + ".json")
        raw_new = reader.read(raw_new_path, optional=True)
        if raw_old is None or raw_new is None:
            continue
        diff = recorded_payload_differences(validation.semantic_payload(raw_old), validation.semantic_payload(raw_new))
        results.append({"label": label, "spec": original["spec"],
            "original_report_sha256": reader.pin(original["report_path"]), "controlled_report_sha256": reader.pin(raw_new_path),
            "same_initial_layout_SHA": (old.get("initial_layout_cache") or {}).get("sha256") == (new.get("initial_layout_cache") or {}).get("sha256"),
            "common_recorded_decisions_work_and_physics_equal": validation.decision_physics_payload(raw_old) == validation.decision_physics_payload(raw_new),
            "full_frozen_semantic_payload_comparison": diff,
            "differences_only_layout_cache_status": not diff["truncated"] and bool(diff["differences"]) and
                all(item["path"] == "/dynamics/layout_cache_status" for item in diff["differences"]),
            "raw_cache_status_not_removed_or_rehashed": True})
    expected = sum(case.get("result") is not None for case in formal_data.get("cases", []))
    return {"complete": controlled.get("complete") is True and len(results) == expected == 11,
        "expected_previously_completed_native_cases": expected, "compared_cases": len(results), "cases": results,
        "new_independent_layout_count": 0, "not_full_2ms_state_or_cross_machine_bitwise_proof": True,
        "planning_or_worker_time_difference_not_claimed_as_algorithm_speedup": True,
        "original_interrupted_case_not_compared_as_if_it_had_a_final_report": True}


def full_clean_replay_evidence(reader, path, smoke):
    audit = reader.read(path, optional=True) if path else None
    if audit is None:
        return {"status": "not_completed", "complete": False, "passed": False, "path": path,
            "full_warm_replay": True, "external_independent_reproduction_completed": False, "new_independent_layout_count": 0}
    source = common.path_in_project(audit.get("source_root", "MISSING_SOURCE"))
    clean_audit = smoke.get("audit") or {}
    checks = {
        "same_actually_created_source_and_new_venv_as_two_case_acceptance":
            source == common.path_in_project(clean_audit.get("isolated_source", "MISSING_CLEAN_SOURCE")) and
            audit.get("new_python_executable") == clean_audit.get("new_python_executable") and
            bool(audit.get("venv_prefix")) and
            Path(audit["venv_prefix"]).resolve() == Path(clean_audit.get("new_python_executable", "MISSING_PYTHON")).resolve().parents[1],
        "explicit_full_warm_fixed_dataset_not_external": audit.get("full_warm_replay") is True and
            audit.get("external_independent_reproduction_completed") is False and audit.get("new_independent_layout_count") == 0 and
            audit.get("new_test_seeds_sampled") is False and audit.get("original_run_not_requalified") is True,
        "same_immutable_archive_as_clean_environment_acceptance":
            audit.get("archive") == {"path": clean_audit.get("archive"), "sha256": clean_audit.get("archive_sha256")} and
            bool(clean_audit.get("archive")) and reader.pin(clean_audit["archive"]) == clean_audit.get("archive_sha256")}
    def source_path(name):
        value = Path(name)
        return common.path_in_project(value if value.is_absolute() else source / publisher.archive_tools.normalized_relative(name))
    read_source = lambda name: reader.read(source_path(name))
    digest_source = lambda name: reader.pin(source_path(name))
    exists_source = lambda name: source_path(name).is_file()
    for field in ("package_manifest", "reference_protocol", "replay_plan", "progress", "summary"):
        info = audit.get(field) or {}
        checks["audit_" + field + "_byte_identity"] = bool(info.get("path")) and digest_source(info["path"]) == info.get("sha256")
    plan_info = audit.get("replay_plan") or {}
    bound, error = None, None
    try:
        if all(checks.values()):
            bound = publisher.published_warm_replay_bindings(plan_info["path"], read_source, digest_source, exists_source, plan_info["sha256"])
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        error = str(exc)
    checks["full24_artifacts_recompute_from_source_native_and_outer_records"] = bound is not None
    if bound:
        plan, summary = read_source(plan_info["path"]), read_source(audit["summary"]["path"])
        checks["audit_counts_qualification_and_awake_equal_bound_full_run"] = (
            audit.get("role") == plan.get("role") and
            audit.get("reference_protocol") == {"path": plan["reference_protocol"], "sha256": plan["reference_protocol_sha256"]} and
            audit.get("package_manifest") == {"path": "PACKAGE_MANIFEST.json", "sha256": plan["package_manifest_sha256"]} and
            audit.get("completed_case_count") == bound["recorded_case_count"] and
            audit.get("complete") is bound["complete"] and audit.get("strict_checks") == bound["checks"] and
            audit.get("candidate_controlled_qualification_passed") is bound["candidate_qualification_passed"] and
            audit.get("reproduction_acceptance_passed") is bound["reproduction_acceptance_passed"] and
            audit.get("all24_native_passed") is bound["all24_native_passed"] and
            audit.get("passed") is bound["all24_total_passed"] and audit.get("keep_awake") == summary.get("keep_awake") and
            audit.get("environment_identity") == plan.get("environment_identity"))
        provenance = plan.get("clean_environment_audit") or {}
        checks["full_run_binds_the_completed_clean_environment_audit_bytes"] = (
            bool(provenance.get("path")) and common.path_in_project(provenance["path"]) == common.path_in_project(smoke["path"]) and
            reader.pin(provenance["path"]) == provenance.get("sha256") and
            audit.get("clean_environment_audit") == provenance and audit.get("guard_source_sha256") == plan.get("guard_source_sha256") and
            audit.get("reference_guard_source_sha256") == plan.get("reference_guard_source_sha256"))
    valid = bool(bound) and all(checks.values())
    complete = valid and bound["complete"]
    passed = complete and bound["reproduction_acceptance_passed"]
    return {"status": "completed_reproduction_passed" if passed else "completed_reproduction_failed" if complete else "not_completed_or_binding_failed",
        "complete": complete, "passed": passed, "path": common.relative(common.path_in_project(path)), "checks": checks,
        "binding_error": error, "binding": bound, "audit": audit,
        "all24_native_observation_passed": (bound or {}).get("all24_native_passed"),
        "candidate_qualification_passed": (bound or {}).get("candidate_qualification_passed"),
        "reproduction_acceptance_passed": (bound or {}).get("reproduction_acceptance_passed"),
        "full_warm_replay": True, "external_independent_reproduction_completed": False, "new_independent_layout_count": 0,
        "warm_vs_mixed_process_time_not_algorithm_speedup": True, "audit_is_package_external_not_a_recursive_ZIP_member": True}


def assemble(args):
    reader = common.Reader()
    plan = read_plan(reader, args.development_plan, args.development_amendment)
    cases = [describe_case(reader, spec, args.development_root) for spec in plan["specs"]]
    by_label = {case["label"]: case for case in cases}
    history = []
    planned = set(by_label)
    for path in sorted(common.path_in_project(args.development_root).glob("*.result.json")):
        row = reader.read(path, optional=True) or {}
        spec = row.get("spec")
        if isinstance(spec, dict) and spec.get("label") not in planned:
            history.append(describe_case(reader, spec, args.development_root))
    delay_pairs = []
    for first, second in (("r5_truth_nav1952525032_v2", "r5_truth_nav1952525032_delay2_hash123_v1"),
                          ("r5_truth_102679_v1", "r5_truth_102679_delay2_hash123_v1")):
        if first in by_label and second in by_label:
            delay_pairs.append(compare(by_label[first], by_label[second], full=True))
    no_op_pairs = []
    for seed in (102337, 102679):
        reference = describe_case(reader, {"implementation": "r3", "seed": seed, "mode": "truth_assisted", "label": f"r4_truth_{seed}_v1",
            "hash_seed": 0, "query_delay_ms": 0., "single": False}, "output/research/ub4_r4/development", generation=prior_report.validation)
        candidate = by_label.get(f"r5_truth_{seed}_v1")
        if candidate:
            no_op_pairs.append({"seed": seed, "reference_case": reference, "fallback_never_invoked": candidate.get("navigation_counts", {}).get("fallback_invoked_count") == 0,
                **compare(reference, candidate)})
    components = [component(reader, path) for path in args.components]
    old = previous_formal(reader)
    current_formal = formal(reader, args.protocol)
    runtime = runtime_budget_evidence(reader, args.runtime_budget_audit, args.protocol, current_formal)
    controlled = controlled_replay_evidence(reader, args.controlled_replay_plan)
    prior_comparison = original_controlled_comparison(reader, current_formal, args.controlled_replay_plan, controlled)
    smoke = package_smoke(reader, args.package_reproduction, args.protocol)
    full_clean = full_clean_replay_evidence(reader, getattr(args, "full_clean_replay_audit", None), smoke)
    mechanism = reader.read(args.mechanism_analysis, optional=True)
    mechanism_checks = mechanism_integrity(reader, mechanism)
    clean_path = "output/research/ub4_r3/clean_environment/clean_environment_verified.json"
    clean = reader.read(clean_path, optional=True) or {}
    clean_ok = (clean.get("dependency_installation_passed") is True and bool(clean.get("checks")) and all(value is True for value in clean["checks"].values()))
    all_available = (plan["passed"] and len(cases) == 12 and all(case["result"] is not None for case in cases) and
        any(case["label"] == "r5_truth_nav1952525032_v1" and case["result"] is not None for case in history) and
        all(row["available"] for row in components) and mechanism is not None and current_formal.get("evidence_accounted", current_formal["evidence_complete"]) and
        smoke["status"] in {"completed", "completed_with_failures"} and
        (runtime["complete_audit_available"] or runtime.get("interrupted_audit_accounted_available")) and controlled["complete"] and full_clean["complete"])
    data = {"schema_version": 1, "release": "U-B4.9-R5", "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "role": "read_only_fixed_plan_summary_not_new_experiment", "development_plan": plan,
        "development": {"counts": common.counts(cases), "unique_seed_count": 10, "cases": cases,
            "delay_and_hash_pairs": delay_pairs, "no_fallback_R4_common_pairs": no_op_pairs,
            "all_actual_root_development_result_count": sum(case["result"] is not None for case in cases) + len(history),
            "retained_preflight_and_additional_history": history, "history_not_counted_as_qualified_plan_cases": True},
        "components": components, "components_passed": bool(components) and all(row["passed"] for row in components),
        "previous_formal": old, "paired_holdout": current_formal, "independent_runtime_budget": runtime,
        "controlled_fixed24_replay": controlled, "navigation_mechanism_analysis": {"path": args.mechanism_analysis,
            "available": mechanism is not None, "integrity": mechanism_checks, "analysis": mechanism},
        "clean_dependency_environment": {"path": clean_path, "passed": clean_ok, "copied_installed_site_packages": clean.get("copied_installed_site_packages"), "network_installation": clean.get("network_installation")},
        "author_side_package_smoke": smoke, "full_clean_replay": full_clean,
        "external_independent_reproduction_completed": False, "hardware_validation_executed": False,
        "all_layout_realtime_or_generalization_established": False, "read_errors": reader.errors,
        "links": [{"path": path, "available": common.path_in_project(path).is_file(), "sha256": reader.pin(path)} for path in LINKS],
        "delivery_boundaries": {"final_summary_is_ZIP_external_delivery": True, "immutable_archive_path": (smoke.get("audit") or {}).get("archive"),
            "immutable_archive_sha256": (smoke.get("audit") or {}).get("archive_sha256"), "this_tool_rebuilds_archive": False,
            "self_archive_hash_audit_not_expected_inside_same_ZIP": True},
        "timing_policy": "Separate task planning from cold-layout total worker wall; fixed extra navigation certificate work is not equal total compute or a realtime guarantee"}
    data["original11_controlled_record_comparison"] = prior_comparison
    data["native_simulation_qualification_passed"] = (plan["passed"] and len(cases) == 12 and all(case["qualification_passed"] for case in cases) and
        data["components_passed"] and mechanism_checks["passed"] and old["R3"]["identity_preserved"] and old["R4"]["identity_and_outcomes_preserved"] and clean_ok and current_formal["passed"] and
        len(delay_pairs) == len(no_op_pairs) == 2 and all(pair["both_qualified"] and pair["equal"] for pair in delay_pairs) and
        all(pair["both_qualified"] and pair["equal"] and pair["fallback_never_invoked"] for pair in no_op_pairs))
    data["simulation_qualification_passed"] = data["native_simulation_qualification_passed"] and runtime["candidate_strict_wall_qualification_passed"]
    data["candidate_controlled_replay_qualification_passed"] = controlled["candidate_controlled_qualification_passed"]
    data["original_run_reclassified_by_replay"] = False
    data["all_planned_evidence_available"] = all_available
    data["delivery_evidence_complete"] = all_available
    data["original_native_qualification"] = current_formal.get("recorded_aggregate_passed")
    data["original_native_complete"] = current_formal["evidence_complete"]
    data["original_strict_wall_observed_failure"] = bool(runtime["over_budget_labels"])
    data["current_controlled_candidate_qualification"] = controlled["candidate_controlled_qualification_passed"]
    data["local_clean_subset_passed"] = smoke["passed"]
    data["local_clean_full24_candidate_qualification"] = full_clean.get("candidate_qualification_passed", False)
    data["local_clean_full24_reproduction_acceptance"] = full_clean["passed"]
    data["passed"] = data["simulation_qualification_passed"] and all_available and smoke["passed"] and not any(error.get("fatal") for error in reader.errors)
    data["input_sha256"] = dict(sorted(reader.inputs.items()))
    return data


def render(data):
    dev, formal_data = data["development"], data["paired_holdout"]
    c = dev["counts"]
    controlled = data["controlled_fixed24_replay"]
    observations = controlled.get("case_outcomes_and_safety", [])
    lines = ["# U-B4.9-R5 导航恢复与仿真复现验收", ""]
    if controlled.get("complete") is True:
        method_results = []
        for method in ("R4", "R5"):
            cases = [row for row in observations
                     if (row.get("spec") or {}).get("label", "").endswith("_" + method.lower())]
            method_results.append(
                f"{method}完整任务{sum(row.get('task_complete') is True for row in cases)}/{len(cases)}布局、"
                f"成功目标{sum(row.get('successes') or 0 for row in cases)}/{3 * len(cases)}、"
                f"安全资格{sum(row.get('safety_checks_passed') is True for row in cases)}/{len(cases)}")
        lines.append("同一登记12个布局的24次受控测试已完成：" + "；".join(method_results) + "。")
        contact_failures = [row for row in observations
            if "no_persistent_contact_loss" in (row.get("failed_native_checks") or [])]
        if contact_failures:
            labels = "、".join(row["spec"]["label"] for row in contact_failures)
            lines.append(f"{labels}均未通过持续轮地接触丢失安全门；即使搬运达到3/3，仍保持安全资格失败。"
                "R5本轮不晋级；下列开发结果不能覆盖本次安全失败。")
        elif data["current_controlled_candidate_qualification"] is False:
            lines.append("R5本轮受控资格未通过，不晋级；完整搬运结果不能替代安全、来源与监督验收。")
        lines.append("")
    lines += [
        f"固定开发计划12项、36目标、10个已观察布局种子：完整任务{c['complete_cases']}/12，资格通过{c['qualification_passed_cases']}/12，缺失或未完成结果{c['unexecuted_or_missing_results']}项。新封存状态为{formal_data['status']}，严格门通过={formal_data['passed']}。", "",
        f"原始批次完成={data['original_native_complete']}，原始native资格={data['original_native_qualification']}，原始严格墙钟已观察失败={data['original_strict_wall_observed_failure']}；这些状态不被后续运行追认。", "",
        f"当前受控候选资格={data['current_controlled_candidate_qualification']}；交付证据齐备={data['delivery_evidence_complete']}；作者本机干净环境固定两例通过={data['local_clean_subset_passed']}；同新环境完整24项暖重放的候选资格={data['local_clean_full24_candidate_qualification']}、参考任务结果匹配验收={data['local_clean_full24_reproduction_acceptance']}。原`simulation_qualification_passed={data['simulation_qualification_passed']}`仅保留旧原始批次口径，不能把它与新的受控资格混为一个结论。", "",
        "## 新增导航恢复", "",
        "R5保留R4的RGB恢复、最终空夹收臂、控制器、力学阈值与父三轮重规划预算。只有原8方向出圈失败时，才增加16、32和64方向分辨率的固定三级局部搜索，额外最多56条射线、2240个距离采样、56次剩余路线A*查询。额外证书计算是真实开销，不等于全方法计算预算完全相同。",
        "返回的短桥必须满足原2 mm连续净空回撤上界、40 mm完整规划保护与12 mm物理净空，并认证67 mm完整到达球。几何候选仍须经过原全力学门及速度搜索；通过后也只能先执行有查询身份绑定的出口检查点，实测停止位置、网格净空和速度契约，再在父预算内重新规划，不能拼接执行未经复验的旧路线尾段。", "",
        "## 固定开发结果与失败记录", ""]
    for case in dev["cases"]:
        nav, execution = case.get("navigation_counts", {}), case.get("protected_execution_counts", {})
        success = case.get("observed_successes")
        lines.append(f"- {case['label']}：{case['status']}，完成{success if success is not None else '未知'}/3；规划{common.format_number(case.get('metrics', {}).get('task_planning_wall_time_s'))} s，完整worker墙钟{common.format_number(case.get('worker_total_wall_s'))} s；新搜索{nav.get('fallback_invoked_count', '未知')}次，出口检查点{execution.get('checkpoint_count', '未知')}次、实测验证{execution.get('verified_exit_count', '未知')}次。")
    lines += ["", f"实际已保存的开发结果共{dev['all_actual_root_development_result_count']}份。原首次导航运行及其他非计划记录另列，不加入12项资格通过数。首次运行即使物理完成3/3，只要来源在运行期间变化，也保持资格失败，不修改原快照或结果。", ""]
    for case in dev["retained_preflight_and_additional_history"]:
        lines.append(f"- 保留记录 {case['label']}：{case['status']}，任务完成={case['task_complete']}，运行期间源码保持不变={case['source_provenance']['internally_unchanged_during_run']}；原失败报告门={case.get('recorded_failed_report_checks')}。")
    lines += ["", "### 延迟扰动与常规对照", ""]
    for pair in dev["delay_and_hash_pairs"]:
        lines.append(f"- {pair['first']} 与 {pair['second']}：独立进程完整记录语义相等={pair['equal']}，两次资格通过={pair['both_qualified']}。")
    for pair in dev["no_fallback_R4_common_pairs"]:
        lines.append(f"- seed {pair['seed']}：R5新搜索未触发={pair['fallback_never_invoked']}；与R4共同决策、工作量和物理摘要相等={pair['equal']}，两次资格通过={pair['both_qualified']}。")
    lines += ["", "摘要比较排除墙钟及新增纯遥测，不等同于每2 ms全状态轨迹逐比特证明。运行内部来源固定与运行结束后工作区来源是否相同分开记录；后处理不把历史失败重新认定为成功。", "",
        "### RGB纯物理运输", ""]
    for case in dev["cases"]:
        if case["spec"]["mode"] != "rgb_physical":
            continue
        payload, obs = case.get("payload_transport", {}), case.get("observation_sources", {})
        lines.append(f"- {case['label']}：RGB控制使用真值XY={obs.get('truth_xy_used_in_rgb_control', '未知')}；无效或缺测记录{obs.get('invalid_or_missed_count', '未知')}；掉落{payload.get('drop_event_count', '未知')}，最大相对平移{common.format_number(payload.get('max_relative_translation_drift_m'), 6)} m、相对转动{common.format_number(payload.get('max_relative_rotation_drift_deg'))}°。")
    lines += ["", "返回名义抓取目标不等于消除实际PD跟踪偏差；放置位置成功也不等于物块完全无转动。恢复期间看不到的目标若移动，缓存不是可靠真值，系统应继续缺测拒绝和有界恢复，不能假称已解决任意遮挡或隐藏移动。", "",
        "## 机制证据与新封存", ""]
    mechanism = data["navigation_mechanism_analysis"]
    lines.append(f"导航机制分析：{mechanism['path']}，已保存={mechanism['available']}。出口检查点中的安全停止、未验证后置条件和后续重规划均保留；不能把最终任务成功写成每个检查点都成功。")
    for row in data["components"]:
        lines.append(f"- {row['path']}：通过={row['passed']}，{row['check_count']}项组件检查，不计作物理任务或新布局。")
    lines.append(f"\n原始新封存未通过的汇总门：{formal_data.get('recorded_failed_aggregate_checks', '尚未生成最终汇总')}。")
    for method in ("R4", "R5"):
        if method in formal_data:
            row = formal_data[method]
            lines.append(f"{method}：完整布局{row['complete_cases']}/{row['expected_cases']}，成功目标{row['observed_successes']}/{row['expected_target_denominator']}，缺失结果{row['unexecuted_or_missing_results']}。")
    for case in formal_data.get("cases", []):
        if case.get("result") is not None and not case["task_complete"]:
            lines.append(f"- 正式未完整 {case['label']}：完成{case.get('observed_successes')}/3；终止类别={json.dumps(case.get('terminal_failure_counts'), ensure_ascii=False)}；规划类别={json.dumps(case.get('terminal_task_planning_categories'), ensure_ascii=False)}；执行中止={case.get('r2_terminal_execution_abort_count')}。")
            for trial in case.get("trial_failure_details", []):
                lines.append(f"  {trial['target_color']}：failure_code={trial['failure_code']}，attempt_count={trial['attempt_count']}；{trial['failure_reason']}。")
    lines += ["", "R4原封存严格失败保持不变：R4为11/12布局、35/36目标，原R2对照为9/12布局、31/36目标。R3原封存也是严格失败，11/12布局、34/36目标，对照10/12布局、34/36目标。新版本不能改写旧结果，也不能更换新测试种子直到通过。安全检查通过与完整任务全部完成是两个不同要求。", "",
        "### 原始运行的独立墙钟预算", "",
        f"原冻结验证器的native正式门={data['independent_runtime_budget']['native_formal_qualification_passed']}；按原timeout逐例核实的R5严格墙钟门={data['independent_runtime_budget']['candidate_strict_wall_qualification_passed']}；原运行综合资格={data['independent_runtime_budget']['effective_original_run_qualification_passed']}。原native结果不改写，但它不能抵消记录wall_s超预算。",
        f"超预算案例：{data['independent_runtime_budget']['over_budget_labels']}；原24完整计时审计={data['independent_runtime_budget']['complete_audit_available']}；中断批次逐项审计已对账={data['independent_runtime_budget'].get('interrupted_audit_accounted_available', False)}。后者不代表原24已执行完毕。低功耗时间不作扣除，不把重放通过用于追认原运行合格。",
        "Windows 8及以后系统的底层等待超时不累计低功耗时段，而原验证器只有wait超时标志、没有结束后wall_s二次门；主机待机事件是计时上下文，不能认定为机器人物理安全故障，也不能减去它来通过预算。[Windows等待说明](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject)。完整worker墙钟还包含初始化和报告开销，不得混作任务搜索时间。", "",
        "### 同一登记24个spec的完整受控验证", "",
        f"受控重放状态={data['controlled_fixed24_replay']['status']}；候选受控资格={data['candidate_controlled_replay_qualification_passed']}。这套资格要求全24按原顺序记录、全24监督和严格墙钟有效、原冻结R5聚合门通过以及临时唤醒申请/同线程清除和来源身份有效。R4合法任务失败不等于监督故障，但R4超时、身份或清理失败也不能豁免。",
        f"全部24份原生验收均合格的更强观察项={data['controlled_fixed24_replay'].get('all24_native_task_observation_passed', '尚未结束')}；各计数={json.dumps(data['controlled_fixed24_replay'].get('counts'), ensure_ascii=False)}。原生验收包含任务、安全与来源等检查，不能把此项False解释为存在未完成搬运的任务；它和candidate_controlled_qualification也不是同一门。",
        "原始登记24槽位中，11份native结果、1份已启动但最终未知的记录和12项未启动状态逐项保留；新版24项另存，不增加独立布局样本量。新版初始6个布局为暖缓存，另外6个布局在首次worker预算内冷生成，不是全部暖启动。临时SystemRequired申请只防自动空闲待机，不改电源计划、显示策略，也不抵抗用户手动休眠；申请成功不等于测量证明整程从未待机。两种缓存/供电条件下的worker或规划耗时差不能直接宣称算法加速。即使受控验证合格，原wall超预算仍失败，原始中断批次不能追认为完成或通过。", "",
        "## 复现范围与工程限制", "",
        f"锁定依赖的本机新环境通过={data['clean_dependency_environment']['passed']}；隔离解压源码和全新venv中的两例验收={data['author_side_package_smoke']['status']}。它只复跑原协议固定首个真值辅助任务和首个RGB纯物理任务，不是完整24例重放、外部独立复现或域外泛化证明。",
        "困难布局的任务规划时间与冷布局初始化墙钟分别报告。有限局部搜索预算、缓存或本批成功不能保证所有布局都在实时上限内；失败应保留可定位的原因和安全停止。",
        "当前没有硬件。台架先核静态轮载和驻车，再核转向响应、制动、夹持与故障反馈。仿真中接触、载荷与部分后置条件仍使用真值，工程落地还需传感器误差、时延、标定和急停验证，不能把仿真门限直接当成实车认证。",
        "发布ZIP与最终包验收报告分开交付，避免把引用自身ZIP哈希的最终审计递归打包。此汇总工具不重建或更改发布包。", ""]
    unsafe = [row for row in data["controlled_fixed24_replay"].get("case_outcomes_and_safety", []) if row.get("safety_checks_passed") is False]
    unknown_safety = [row for row in data["controlled_fixed24_replay"].get("case_outcomes_and_safety", []) if row.get("safety_checks_passed") is None]
    lines += ["### 受控完整任务中的安全未通过记录", ""]
    if unsafe:
        lines.append("以下记录即使搬运达到3/3，也保持安全资格失败。持续离地与单步2 ms接触开闭分别判断；较大的持续轮地间隙不能解释成此前的单步微抖动，也不直接等同于整车已倾覆。")
        for row in unsafe:
            lines.append(f"- {row['spec']['label']}：完成{row.get('successes')}/3，安全门={row.get('safety_checks_passed')}，未通过项={row.get('failed_native_checks')}；持续离地事件{row.get('persistent_contact_loss_event_count')}，单轮最长持续{common.format_number(row.get('max_persistent_contact_loss_s'), 6)} s，累计轮·s={common.format_number(row.get('total_persistent_wheel_contact_loss_s'), 6)}；最大轮地间隙{common.format_number(row.get('max_wheel_ground_gap_m'), 6)} m，最大横滚{common.format_number(row.get('max_abs_roll_deg'), 3)}°。")
    else:
        lines.append("当前已绑定结果未列出安全失败记录；若受控汇总尚未完成，此句不构成全24项安全通过的结论。")
    if unknown_safety:
        lines.append(f"另有{len(unknown_safety)}项缺少已确认安全资格数据，保持未知/未验证，不补成零风险，也不把缺数据直接解释为物理倾覆。")
    comparison = data["original11_controlled_record_comparison"]
    lines += ["### 原11份完成记录与受控版本的逐字段核对", "",
        f"已比较{comparison['compared_cases']}/{comparison['expected_previously_completed_native_cases']}；完整性={comparison['complete']}。共同决策/工作量/物理记录相等{sum(row['common_recorded_decisions_work_and_physics_equal'] for row in comparison['cases'])}份；完整冻结semantic完全相等{sum(row['full_frozen_semantic_payload_comparison']['equal'] for row in comparison['cases'])}份；仅布局缓存状态标记不同{sum(row['differences_only_layout_cache_status'] for row in comparison['cases'])}份。所有差异路径及两个原始报告SHA保留在机器可读汇总，不删除缓存标记来制造完整相等，也不把它当逐2 ms全状态比特或跨机器保证。", "",
        "### 作者本机新环境完整24项暖缓存重放", "",
        f"状态={data['full_clean_replay']['status']}；候选资格={data['full_clean_replay'].get('candidate_qualification_passed', False)}；原24项任务完成/成功数/native资格逐项匹配的复现验收={data['full_clean_replay']['passed']}；全部24份原生验收均合格观察项={data['full_clean_replay'].get('all24_native_observation_passed', '尚未完成')}。原生验收包含任务、安全与来源等检查，不等同于搬运完成率。它使用已发布12份输入的暖缓存，逐项严格1800秒墙钟、同源码/模型/依赖身份和临时唤醒清除独立复验；普通基线任务失败若被准确重现，不等于监督或复现故障。不构成新数据集、额外独立布局、冷启动加速、外部独立复现或硬件试验。最终审计在ZIP外，不能递归收入同一发布包。", ""]
    lines += ["R4先前完成报告中的后处理器哈希表示当时运行快照，原ZIP和隔离源码保留其旧字节。当前工作区的通用复现工具后来扩展支持R5，因此不能宣称R4历史汇总全部223个输入文件仍与当前工作区一致；原执行闭包与正式125文件保持冻结。", ""]
    for link in data["links"]:
        if link["available"]:
            lines.append(f"- [{link['path']}](<{(ROOT / link['path']).as_posix()}>)")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-plan", default=PLAN)
    parser.add_argument("--development-amendment", default=AMENDMENT)
    parser.add_argument("--development-root", default=f"{BASE}/development")
    parser.add_argument("--protocol", default=f"{BASE}/paired_holdout/protocol.json")
    parser.add_argument("--components", nargs="+", default=list(DEFAULT_COMPONENTS))
    parser.add_argument("--mechanism-analysis", default=f"{BASE}/development/navigation_repair_analysis.json")
    parser.add_argument("--package-reproduction", "--package-audit", dest="package_reproduction", default=f"{BASE}/isolated_package_acceptance_v1/reproduction_audit.json")
    parser.add_argument("--runtime-budget-audit", default=f"{BASE}/runtime_budget/audit_original_interrupted_final_v1.json")
    parser.add_argument("--controlled-replay-plan", default=publisher.CONTROLLED_V2_PLAN)
    parser.add_argument("--full-clean-replay-audit", help="Package-external audit from the new-venv fixed24 warm replay")
    parser.add_argument("--output-summary", default=f"{BASE}/clean_runtime_summary.json")
    parser.add_argument("--output-report", default="output/research/ub4_r5_completion_report.md")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    summary_path, report_path = common.path_in_project(args.output_summary), common.path_in_project(args.output_report)
    if summary_path == report_path or summary_path.exists() or report_path.exists():
        raise FileExistsError("Use distinct new output files; preserve every earlier summary and failed result")
    data = assemble(args)
    if not args.allow_incomplete and not data["all_planned_evidence_available"]:
        print(json.dumps({"written": False, "reason": "Fixed planned evidence remains incomplete", "development": data["development"]["counts"],
            "formal": data["paired_holdout"]["status"], "package": data["author_side_package_smoke"]["status"]}, ensure_ascii=True))
        raise SystemExit(2)
    data["output_summary"] = common.relative(summary_path)
    serialized, prose = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", render(data)
    for path, content in ((summary_path, serialized), (report_path, prose)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    print(json.dumps({"written": True, "passed": data["passed"], "simulation_qualification_passed": data["simulation_qualification_passed"],
        "original_native_qualification": data["original_native_qualification"], "original_native_complete": data["original_native_complete"],
        "current_controlled_candidate_qualification": data["current_controlled_candidate_qualification"],
        "delivery_evidence_complete": data["delivery_evidence_complete"], "local_clean_subset_passed": data["local_clean_subset_passed"],
        "local_clean_full24_candidate_qualification": data["local_clean_full24_candidate_qualification"],
        "local_clean_full24_reproduction_acceptance": data["local_clean_full24_reproduction_acceptance"],
        "summary": common.relative(summary_path), "report": common.relative(report_path)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
