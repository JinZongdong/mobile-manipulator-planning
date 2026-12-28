"""Read-only R4 evidence summary with fixed denominators and NEW outputs.

No simulator, seed sampler, source edit, installation or experiment is run.
Missing tasks are not completed; component fixtures are not physical trials.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import package_release_r4 as publisher
import summarize_release_acceptance as common
import validation_ub4_r3 as old_validation
import validation_ub4_r4 as validation

ROOT = Path(__file__).resolve().parent
BASE = "output/research/ub4_r4"
DEVELOPMENT = (
    ("r4_rgb02_nominal_and_cleanup_v1", 1950531642, "rgb_physical", 0, 0.),
    ("r4_rgb_71011_v1", 71011, "rgb_physical", 0, 0.),
    ("r4_rgb01_regression_v1", 1673373398, "rgb_physical", 0, 0.),
    ("r4_rgb03_regression_v1", 1204748716, "rgb_physical", 0, 0.),
    ("r4_rgb04_regression_v1", 1224492958, "rgb_physical", 0, 0.),
    ("r4_truth_102337_v1", 102337, "truth_assisted", 0, 0.),
    ("r4_truth_102679_v1", 102679, "truth_assisted", 0, 0.),
    ("r4_truth_102679_delay2_hash123_v1", 102679, "truth_assisted", 123, 2.),
    ("r4_truth_physical_81119_v1", 81119, "truth_physical", 0, 0.),
)
ABLATIONS = (("nominal_only_rgb02_v1", "nominal_only"), ("cleanup_only_rgb02_v1", "cleanup_only"))
DEFAULT_COMPONENTS = (
    f"{BASE}/development/observation_contracts_v2.json",
    "output/research/ub4_r4_development/components/recovery_v2.json",
    f"{BASE}/components/integration_v1.json", f"{BASE}/components/runner_v3.json",
    f"{BASE}/components/publication_v2.json",
)
LINKS = ("REPRODUCIBILITY_UB4_R4.md", "external_reproduction_ub4_r4.md",
    "output/research/bench_validation_plan.md", "output/research/bench_validation_protocol_template.json",
    "run_project_ub4_r4.py", "run_project_ub4_r4.ps1", "validation_ub4_r4.py",
    "package_release_r4.py", "reproduce_published_package.py", "report_release_r4.py",
    "development_r4_recovery_ablation.py", "analyze_recovery_ablation.py", "analyze_navigation_failure.py",
    f"{BASE}/development/navigation_corner_diagnosis.md")


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def spec_for(label, seed, mode, hash_seed=0, delay=0.):
    return {"implementation": "r3", "seed": seed, "mode": mode, "label": label,
        "hash_seed": hash_seed, "query_delay_ms": delay, "single": False}


def observation_summary(raw):
    observation = raw.get("control_observation", {})
    records = observation.get("records", [])
    return {"truth_xy_used_in_rgb_control": observation.get("truth_xy_used_in_rgb_control"),
        "record_count": len(records), "valid_count": sum(row.get("valid") is True for row in records),
        "invalid_or_missed_count": sum(row.get("valid") is not True for row in records),
        "source_counts": dict(Counter(str(row.get("source", "unknown")) for row in records)),
        "cached_record_count": sum(row.get("is_cached_estimate") is True for row in records),
        "raw_records_preserved_in_linked_report": True}


def raw_details(raw):
    summary, dynamics = raw.get("summary", {}), raw.get("dynamics", {})
    return {"metrics": {key: summary.get(key) for key in common.METRICS},
        "perception_mode": raw.get("perception_mode"), "transport": raw.get("transport"),
        "software_variant": raw.get("software_variant"), "release": raw.get("ub4_v9_release"),
        "component_configuration": raw.get("ub4_r4_component_configuration"),
        "layout_cache_loading_status": dynamics.get("layout_cache_status"),
        "observation_sources": observation_summary(raw),
        "rgb_recovery": raw.get("ub4_r3_rgb_recovery", {}),
        "nominal_recovery": raw.get("ub4_r4_observation_recovery", {}),
        "final_failure_recovery": raw.get("ub4_r4_final_failure_recovery", {}),
        "payload_transport": dynamics.get("payload_transport", {}),
        "raw_contact": {key: dynamics.get(key) for key in ("raw_contact_open_count", "raw_contact_close_count",
            "raw_contact_transition_count", "raw_zero_contact_s", "max_raw_zero_contact_s", "max_wheel_ground_gap_m",
            "persistent_contact_loss_s", "persistent_contact_loss_events", "wheel_load_p01_n", "wheel_load_p05_n")},
        "trial_evidence": [common.probe_evidence(trial) for trial in raw.get("trials", [])],
        "terminal_failure_counts": summary.get("terminal_failure_counts"),
        "terminal_task_planning_categories": summary.get("terminal_task_planning_categories"),
        "r2_terminal_execution_abort_count": summary.get("r2_terminal_execution_abort_count"),
        "trial_failure_details": [{"target_color": trial.get("target_color"), "success": trial.get("success"),
            "failure_code": trial.get("failure_code"), "failure_reason": trial.get("failure_reason"),
            "attempt_count": trial.get("attempt_count")} for trial in raw.get("trials", [])],
        "target_order": [trial.get("target_color") for trial in raw.get("trials", [])],
        "execution_feedback": raw.get("planning", {}).get("execution_feedback", {})}


def describe_case(reader, spec, directory, *, row=None, old_generation=False):
    directory = common.path_in_project(directory)
    label = spec["label"]
    report_path, result_path = directory / (label + ".json"), directory / (label + ".result.json")
    persisted = reader.read(result_path, optional=True)
    aggregate_matches = row is None or row == persisted
    row = persisted if row is None else row
    raw = reader.read(report_path, optional=True, failed_evidence_allowed=True)
    started = reader.read(directory / (label + ".started.json"), optional=True)
    startup_PS = (started or {}).get("source_sha256", {}).get("run_project_ub4_r4.ps1")
    current_PS = reader.pin("run_project_ub4_r4.ps1")
    item = {"label": label, "spec": spec, "expected_targets": 3, "result": row,
        "result_path": common.relative(result_path), "report_path": common.relative(report_path),
        "status": "not_completed", "task_complete": False, "qualification_passed": False,
        "observed_successes": None, "started_evidence_present": (directory / (label + ".started.json")).is_file()}
    item["launcher_provenance"] = {"startup_PS_sha256": startup_PS, "current_PS_sha256": current_PS,
        "startup_matches_current_PS": startup_PS == current_PS if startup_PS is not None else None,
        "historical_development_not_rebound_to_later_launcher_source": True,
        "physics_source_identity_during_run_is_recorded_separately": True}
    if row is None:
        return item
    checks = {"aggregate_row_matches_persisted_result": aggregate_matches,
        "exact_requested_spec": row.get("spec") == spec,
        "report_hash": raw is not None and reader.pin(report_path) == row.get("report_sha256"),
        "log_hash": bool(row.get("log_sha256")) and reader.pin(directory / (label + ".log")) == row.get("log_sha256"),
        "process_and_full_qualification": row.get("returncode") == 0 and row.get("timed_out") is False and
            row.get("source_unchanged") is True and row.get("cleanup_unconfirmed") is False and
            (row.get("report_processing_valid") is True or
                (old_generation and "report_processing_valid" not in row and raw is not None)) and
            bool(row.get("checks")) and
            all(value is True for value in row.get("checks", {}).values())}
    if row.get("handshake_sha256"):
        checks["handshake_bytes"] = reader.pin(directory / (label + ".handshake.json")) == row["handshake_sha256"]
    if raw is not None:
        summary = raw.get("summary", {})
        generation = old_validation if old_generation else validation
        checks.update({"row_summary_matches_raw": row.get("summary") == summary,
            "recorded_full_digest_matches_raw": row.get("semantic_sha256") == digest(generation.semantic_payload(raw)),
            "recorded_common_digest_matches_raw": row.get("decision_physics_sha256") == digest(generation.decision_physics_payload(raw)),
            "recomputed_report_checks": all(generation.report_checks(raw, spec["mode"], 3, spec["implementation"]).values())})
        item.update(raw_details(raw))
        item.update({"task_complete": summary.get("successes") == summary.get("trials") == 3,
            "observed_successes": summary.get("successes"), "worker_total_wall_s": row.get("wall_s"),
            "semantic_sha256": digest(validation.semantic_payload(raw)),
            "decision_physics_sha256": digest(validation.decision_physics_payload(raw))})
    item["evidence_checks"] = checks
    item["historical_processing_field_absent_revalidated_from_bound_raw"] = bool(
        old_generation and "report_processing_valid" not in row and raw is not None)
    item["qualification_passed"] = row.get("passed") is True and all(checks.values())
    item["status"] = "qualified" if item["qualification_passed"] else "recorded_not_qualified"
    return item


def describe_ablation(reader, label, variant, directory):
    directory = common.path_in_project(directory)
    row = reader.read(directory / (label + ".result.json"), optional=True)
    raw = reader.read(directory / (label + ".json"), optional=True, failed_evidence_allowed=True)
    expected = {"nominal_recovery_active": variant == "nominal_only", "final_failure_recovery_active": variant == "cleanup_only"}
    item = {"label": label, "variant": variant, "seed": 1950531642, "expected_targets": 3,
        "status": "not_completed", "observed_successes": None, "task_complete": False,
        "normal_R4_qualification": False, "is_new_independent_layout": False,
        "result_path": common.relative(directory / (label + ".result.json")),
        "report_path": common.relative(directory / (label + ".json"))}
    if row is None:
        return item
    error = row.get("error")
    normal_checks = validation.report_checks(raw, "rgb_physical", 3, "r3") if raw is not None else {}
    allowed_incomplete_exit = bool(error == {"type": "SystemExit", "message": "1"} and raw is not None and
        raw.get("summary", {}).get("trials") == 3 and raw.get("summary", {}).get("successes", 3) < 3 and
        all(value is True for key, value in normal_checks.items() if key not in
            {"all_requested_targets_complete", "R4_both_declared_recovery_components_active"}))
    checks = {"explicit_ablation_role": row.get("role") == "observed_R4_component_ablation_not_registered_qualification" and
        row.get("registered_qualification") is False, "variant_and_seed": row.get("variant") == variant and row.get("seed") == 1950531642,
        "source_unchanged": row.get("source_unchanged") is True,
        "terminal_status_understood": error is None or allowed_incomplete_exit,
        "raw_bytes_bound": raw is not None and reader.pin(directory / (label + ".json")) == row.get("report_sha256"),
        "declared_disabled_component": (raw or {}).get("ub4_r4_component_configuration") == expected}
    if raw is not None:
        item.update(raw_details(raw))
        item["observed_successes"] = raw.get("summary", {}).get("successes")
        item["task_complete"] = raw.get("summary", {}).get("successes") == raw.get("summary", {}).get("trials") == 3
        checks["cannot_pass_normal_R4_gate"] = not all(validation.report_checks(raw, "rgb_physical", 3, "r3").values())
        checks["row_summary_matches_raw"] = row.get("summary") == raw.get("summary")
        checks["decision_physics_digest_matches_raw"] = row.get("decision_physics_sha256") == digest(validation.decision_physics_payload(raw))
        item["decision_physics_sha256"] = digest(validation.decision_physics_payload(raw))
    item.update({"status": "recorded_ablation" if all(checks.values()) else "recorded_ablation_evidence_failed",
        "evidence_checks": checks, "recorded": True, "worker_total_wall_s": row.get("wall_s"),
        "harness_error": error, "normal_incomplete_task_SystemExit1": allowed_incomplete_exit,
        "normal_R4_checks": normal_checks})
    return item


def compare(first, second, full=False):
    key = "semantic_sha256" if full else "decision_physics_sha256"
    a, b = first.get("metrics", {}).get("task_planning_wall_time_s"), second.get("metrics", {}).get("task_planning_wall_time_s")
    return {"first": first["label"], "second": second["label"], "both_qualified": first["qualification_passed"] and second["qualification_passed"],
        "comparison": "full_R4_semantics" if full else "common_decisions_work_and_physics", "equal": bool(first.get(key)) and first.get(key) == second.get(key),
        "first_digest": first.get(key), "second_digest": second.get(key), "reference_planning_s": a, "R4_or_delay_planning_s": b,
        "descriptive_planning_ratio": b / a if common.numeric(a) and a > 0 and common.numeric(b) else None,
        "whole_process_wall_not_used_as_search_speedup": True}


def prior_R3(reader):
    path = validation.R3_PROTOCOL.parent / "summary.json"
    summary = reader.read(path, optional=True) or {}
    rows = summary.get("cases", [])
    successes = {method: sum((row.get("summary") or {}).get("successes", 0) for row in rows
        if row.get("spec", {}).get("implementation") == method) for method in ("r2", "r3")}
    checks = {"original_strict_failure_preserved": summary.get("passed") is False,
        "R3_original_11_of_12_and_34_of_36": summary.get("R3_complete_layouts") == 11 and successes["r3"] == 34,
        "R2_original_10_of_12_and_34_of_36": summary.get("R2_complete_layouts") == 10 and successes["r2"] == 34,
        "R3_all_frozen_sources_and_formal_artifacts_preserved": validation.preserved_R3_identity()["passed"]}
    return {"path": common.relative(path), "checks": checks, "identity_preserved": all(checks.values()),
        "strict_qualification_passed": summary.get("passed"), "R3_complete_layouts": summary.get("R3_complete_layouts"),
        "R2_complete_layouts": summary.get("R2_complete_layouts"), "successes": successes,
        "layout_denominator_per_method": 12, "target_denominator_per_method": 36,
        "reclassified_as_new_R4_test": False}


def formal(reader, protocol_path):
    protocol_path = common.path_in_project(protocol_path)
    protocol = reader.read(protocol_path, optional=True)
    if protocol is None:
        return {"status": "not_registered_or_missing", "passed": False, "protocol": common.relative(protocol_path),
            "planned_case_count": 24, "planned_layouts_per_method": 12, "registered_case_count": 0, "cases": []}
    summary, progress = reader.read(protocol_path.parent / "summary.json", optional=True), reader.read(protocol_path.parent / "progress.json", optional=True)
    rows = (summary or {}).get("cases", (progress or {}).get("rows", []))
    by_label = {row["spec"]["label"]: row for row in rows}
    cases = [describe_case(reader, spec, protocol_path.parent / "cases", row=by_label.get(spec["label"])) for spec in protocol["cases"]]
    identity = validation.verify(protocol_path)
    checks = {"source_protocol_and_all_R3_identity": identity["passed"], "all_registered_cases_recorded": len(rows) == len(protocol["cases"]),
        "progress_complete": (progress or {}).get("complete") is True,
        "original_role_preserved": (summary or {}).get("role") == (progress or {}).get("role") == protocol.get("role"),
        "summary_bound_to_protocol": (summary or {}).get("reference_protocol_sha256") == reader.pin(protocol_path)}
    detail = None
    if summary is not None and checks["progress_complete"]:
        try:
            publisher.registered_evidence_bindings(common.relative(protocol_path),
                lambda name: reader.read(name), lambda name: reader.pin(name), lambda name: common.path_in_project(name).is_file())
            checks["full_formal_publication_graph"] = True
        except (ValueError, KeyError, TypeError) as exc:
            checks["full_formal_publication_graph"] = False
            detail = str(exc)
    else:
        checks["full_formal_publication_graph"] = False
    all_complete = all(checks.values())
    passed = all_complete and summary.get("passed") is True
    return {"status": "completed_strict_gate_passed" if passed else "completed_strict_gate_failed" if all_complete else "not_completed_or_identity_failed",
        "passed": passed, "recorded_aggregate_passed": (summary or {}).get("passed"), "protocol": common.relative(protocol_path),
        "original_summary_path": common.relative(protocol_path.parent / "summary.json"),
        "recorded_aggregate_checks": (summary or {}).get("checks"),
        "recorded_failed_aggregate_checks": [key for key, value in summary.get("checks", {}).items() if value is not True] if summary else None,
        "recorded_paired_layouts": (summary or {}).get("paired_layouts"),
        "registered_case_count": len(protocol["cases"]), "checks": checks, "graph_error": detail,
        "R2": common.counts([case for case in cases if case["spec"]["implementation"] == "r2"]),
        "R4": common.counts([case for case in cases if case["spec"]["implementation"] == "r3"]), "cases": cases,
        "strict_completion_failure_is_not_automatically_unsafe": True}


def package_smoke(reader, path, protocol_path):
    if path is None:
        return {"status": "not_completed", "passed": False, "path": None, "full_protocol_replayed": False,
            "external_independent_reproduction_completed": False}
    audit = reader.read(path, optional=True)
    isolated_source = (audit or {}).get("isolated_source")
    manifest_path = Path(isolated_source) / "PACKAGE_MANIFEST.json" if isolated_source else None
    manifest = reader.read(manifest_path, optional=True) if manifest_path else None
    archive_path = (audit or {}).get("archive")
    protocol_digest = reader.pin(protocol_path)
    checks = {"completed_audit": (audit or {}).get("stage") == "completed" and (audit or {}).get("passed") is True,
        "actual_R4_release": (audit or {}).get("release") == "U-B4.9-R4",
        "no_network_or_site_package_copy": (audit or {}).get("network_dependency_installation") is False and
            (audit or {}).get("copied_installed_site_packages") is False,
        "two_fixed_complete_cases_not_external": (audit or {}).get("full_protocol_replayed") is False and
            (audit or {}).get("external_independent_reproduction_completed") is False and
            len((audit or {}).get("subset_summary", {}).get("rows", [])) == 2,
        "manifest_R4_runner_and_alias": (manifest or {}).get("release") == "U-B4.9-R4" and
            (manifest or {}).get("validation_runner_source") == "validation_ub4_r4.py" and
            (manifest or {}).get("implementation_mapping") == validation.IMPLEMENTATION_MAPPING,
        "manifest_and_replay_protocol_cross_binding": bool(protocol_digest) and
            (manifest or {}).get("qualification_protocol_sha256") == protocol_digest and
            (audit or {}).get("reference_protocol_sha256") == protocol_digest and
            (audit or {}).get("subset_summary", {}).get("reference_protocol_sha256") == protocol_digest,
        "audited_archive_bytes_unchanged": bool(archive_path) and reader.pin(archive_path) == (audit or {}).get("archive_sha256")}
    return {"status": "completed" if all(checks.values()) else "not_completed" if audit is None else "not_completed_or_failed", "passed": all(checks.values()),
        "path": common.relative(common.path_in_project(path)), "checks": checks, "audit": audit,
        "package_manifest_path": common.relative(manifest_path) if manifest_path else None,
        "package_manifest_release": (manifest or {}).get("release"),
        "full_protocol_replayed": False, "external_independent_reproduction_completed": False}


def assemble(args):
    reader = common.Reader()
    cases = [describe_case(reader, spec_for(*item), args.development_root) for item in DEVELOPMENT]
    ablations = [describe_ablation(reader, label, variant, args.development_root) for label, variant in ABLATIONS]
    by_label = {case["label"]: case for case in cases}
    pairs = []
    for seed in (102337, 102679):
        reference = describe_case(reader, {"implementation": "r2", "seed": seed, "mode": "truth_assisted",
            "label": f"v2_clean_r2_{seed}", "hash_seed": 0, "query_delay_ms": 0., "single": False},
            "output/research/ub4_r3/clean_runtime", old_generation=True)
        pairs.append({"seed": seed, "reference_case": reference,
            **compare(reference, by_label[f"r4_truth_{seed}_v1"])})
    delay = compare(by_label["r4_truth_102679_v1"], by_label["r4_truth_102679_delay2_hash123_v1"], full=True)
    components = [common.component(reader, path) for path in args.components]
    for row in components:
        payload = reader.read(row["path"], optional=True) or {}
        row["inherited_contract_count"] = payload.get("inherited_R3_contract_count", payload.get("inherited_R3_publication_contract_count"))
    clean_path = "output/research/ub4_r3/clean_environment/clean_environment_verified.json"
    clean = reader.read(clean_path, optional=True) or {}
    clean_summary = {"path": clean_path, "passed": clean.get("dependency_installation_passed") is True and
        bool(clean.get("checks")) and all(value is True for value in clean.get("checks", {}).values()),
        "installed_dependency_count": clean.get("installed_dependency_count"), "network_installation": clean.get("network_installation"),
        "copied_installed_site_packages": clean.get("copied_installed_site_packages"), "external_independent_reproduction_completed": False}
    old, frozen, smoke = prior_R3(reader), formal(reader, args.protocol), package_smoke(reader, args.package_reproduction, args.protocol)
    ablation_analysis = reader.read(args.ablation_analysis, optional=True)
    navigation_diagnosis = reader.read(args.navigation_diagnosis, optional=True)
    launcher_probe = reader.read(args.launcher_probe, optional=True)
    launch_captures = [{"path": f"{BASE}/development/{name}",
        "capture": reader.read(f"{BASE}/development/{name}", optional=True)} for name in
        ("launcher_initial_failure.json", "launcher_initial_failure_v2.json")]
    selected_capture = next((row for row in reversed(launch_captures)
        if (row["capture"] or {}).get("capture_valid") is True), None)
    links = [{"path": path, "available": common.path_in_project(path).is_file(), "sha256": reader.pin(path)} for path in LINKS]
    data = {"schema_version": 1, "release": "U-B4.9-R4", "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "role": "existing_evidence_only_fixed_development_and_ablation_denominators_separate_from_new_formal_test",
        "development": {"counts": common.counts(cases), "unique_seed_count": len({item[1] for item in DEVELOPMENT}), "cases": cases,
            "truth_pairs": pairs, "102679_delay_semantics": delay},
        "component_ablations": {"expected_case_count": len(ABLATIONS), "expected_target_denominator": 6,
            "recorded_cases": sum(row.get("recorded") is True for row in ablations), "cases": ablations,
            "normal_qualification_denominator_includes_ablations": False, "new_independent_layout_count": 0,
            "mechanism_analysis_path": args.ablation_analysis, "mechanism_analysis": ablation_analysis,
            "nominal_only_common_digest_equals_full_R4": bool(ablations[0].get("decision_physics_sha256")) and
                ablations[0].get("decision_physics_sha256") == by_label["r4_rgb02_nominal_and_cleanup_v1"].get("decision_physics_sha256")},
        "components": components, "components_passed": all(row["passed"] for row in components),
        "previous_R3_formal": old, "paired_holdout": frozen, "clean_environment": clean_summary,
        "navigation_geometry_diagnosis": {"path": args.navigation_diagnosis,
            "available": navigation_diagnosis is not None, "diagnosis": navigation_diagnosis,
            "scope": "read_only_geometry_of_observed_failure_not_Astar_mechanics_or_physical_validation",
            "geometric_bridge_certificate_is_only_a_candidate": True,
            "implemented_in_frozen_R4": False, "new_test_layout": False},
        "author_side_package_smoke": smoke, "links": links, "external_independent_reproduction_completed": False,
        "launcher_compatibility": {"probe_path": args.launcher_probe, "probe": launcher_probe,
            "passed": (launcher_probe or {}).get("passed") is True,
            "initial_failure_path": selected_capture["path"] if selected_capture else None,
            "initial_failure": selected_capture["capture"] if selected_capture else None,
            "capture_history": launch_captures,
            "first_capture_note": "The first capture used -File and returned 0: capture_valid=false, not valid evidence of the interactive failure. The valid v2 uses -Command, returns 1 and retains -File success separately.",
            "development_source_policy": "Development retains each run's before/after identity from before the final PS fix; the new formal protocol pins the final launcher",
            "old_R3_launcher_changed": False, "entry_fix_counted_as_physical_task": False},
        "hardware_validation_executed": False, "out_of_domain_generalization_established": False,
        "read_errors": reader.errors, "input_sha256": dict(sorted(reader.inputs.items())),
        "delivery_boundaries": {"immutable_archive_path": (smoke.get("audit") or {}).get("archive"),
            "immutable_archive_sha256": (smoke.get("audit") or {}).get("archive_sha256"),
            "final_post_acceptance_summary_is_ZIP_external_delivery": True,
            "archive_may_contain_pre_release_document_snapshot": True,
            "archive_rebuilt_by_summary_tool": False,
            "audit_with_archive_own_hash_not_expected_inside_same_archive": True},
        "timing_policy": "Keep worker wall (including layout initialization) separate from task-planning wall; compare same mode and physics; no realtime guarantee"}
    data["simulation_qualification_passed"] = (all(case["qualification_passed"] for case in cases) and data["components_passed"] and
        data["launcher_compatibility"]["passed"] and
        old["identity_preserved"] and clean_summary["passed"] and frozen["passed"] and delay["both_qualified"] and delay["equal"] and
        all(pair["both_qualified"] and pair["equal"] for pair in pairs))
    data["all_planned_evidence_available"] = (all(case["result"] is not None for case in cases) and
        all(row.get("recorded") is True for row in ablations) and frozen["status"].startswith("completed_") and smoke["status"] == "completed")
    data["passed"] = (data["simulation_qualification_passed"] and data["all_planned_evidence_available"] and smoke["passed"] and
        all(row["status"] == "recorded_ablation" for row in ablations))
    return data


def render(data):
    dev, previous, formal_data = data["development"], data["previous_R3_formal"], data["paired_holdout"]
    count = dev["counts"]
    lines = ["# U-B4.9-R4 仿真修补与复现验收", "",
        f"固定开发计划9项、27个目标：完整任务{count['complete_cases']}/9，资格通过{count['qualification_passed_cases']}/9，未完成或缺失结果{count['unexecuted_or_missing_results']}项。新封存状态：{formal_data['status']}。",
        f"仿真综合验收通过：{data['simulation_qualification_passed']}；发布包作者侧验收：{data['author_side_package_smoke']['status']}。未执行项保留在分母中。", "",
        "## 修补范围与旧版本结果", "",
        "R4在原U-B4.9方法和冻结力学安全门上，修正RGB复观后返回名义抓取目标，并在最终空夹失败后受控收臂。它不增加抓取重试预算，不把瞬态执行误差当成返回目标，也不放宽原安全阈值。",
        f"上一套R3封存结果保持原状：R3为{previous['R3_complete_layouts']}/12个完整布局、34/36个目标，R2为{previous['R2_complete_layouts']}/12个完整布局、34/36个目标；原严格晋级门未通过。安全检查通过与所有任务完成是不同条件。R3的观察案例可用于R4开发，但不能改称新的封存测试。", "",
        "## 固定开发任务", ""]
    for case in dev["cases"]:
        m = case.get("metrics", {})
        lines.append(f"- {case['label']}：{case['status']}，完成{case.get('observed_successes') if case.get('observed_successes') is not None else '未知'}/3；任务规划{common.format_number(m.get('task_planning_wall_time_s'))} s，完整worker墙钟{common.format_number(case.get('worker_total_wall_s'))} s。")
    lines += ["", "整进程耗时含布局初始化、控制、观测及报告开销，不能直接当成任务搜索加速比。困难布局尾延迟仍需按实测报告，不能由缓存命中率或有限搜索预算推断实时保证。", "",
        "### 真值对照与延迟扰动", ""]
    for pair in dev["truth_pairs"]:
        lines.append(f"- seed {pair['seed']}：R2/R4共同决策、逻辑工作量和物理摘要相等={pair['equal']}，两次资格均通过={pair['both_qualified']}；规划耗时比R4/R2={common.format_number(pair['descriptive_planning_ratio'])}。")
    lines += ["", f"102679延迟2 ms及哈希种子123的独立进程回放：完整R4语义相等={dev['102679_delay_semantics']['equal']}，两次资格均通过={dev['102679_delay_semantics']['both_qualified']}。这项比较不包含墙钟遥测，不等于每一步全状态轨迹比特相同。", "",
        "### RGB纯物理搬运", ""]
    for case in dev["cases"]:
        if case["spec"]["mode"] != "rgb_physical":
            continue
        payload, obs = case.get("payload_transport", {}), case.get("observation_sources", {})
        lines.append(f"- {case['label']}：运输={case.get('transport', '未完成')}；RGB控制使用物块真值={obs.get('truth_xy_used_in_rgb_control', '未测')}；缺测/无效记录{obs.get('invalid_or_missed_count', '未测')}。掉落{payload.get('drop_event_count', '未测')}，相对平移漂移{common.format_number(payload.get('max_relative_translation_drift_m'), 6)} m，相对转动漂移{common.format_number(payload.get('max_relative_rotation_drift_deg'))}°。")
        for trial in case.get("trial_evidence", []):
            probes = sum(row["probe_pass_evidenced_by_control_log"] for row in trial["attempts"])
            lines.append(f"  {trial['color']}：有日志的无辅助试抬通过{probes}次；最终视觉区域判定={trial['final_scene_visual_on_zone']}，独立真值区域评价={trial['final_scene_on_zone_truth_evaluation']}。")
    lines += ["", "位置放置成功不等于物块姿态刚性保持；相对转动、滑移和已恢复的RGB缺测均保留。RGB控制不借用目标真值坐标，也不意味着接触、夹持和独立落点评价已全部转换为真实传感器。", "",
        "## 两项机制消融", "",
        "同一已观察布局1950531642分别关闭一个恢复组件，固定2项、6目标另列。消融不能通过完整R4资格门；它们不是新增独立布局，也不计入正常开发9项或新封存分母。"]
    for row in data["component_ablations"]["cases"]:
        lines.append(f"- {row['label']}：{row['status']}，完成{row.get('observed_successes') if row.get('observed_successes') is not None else '未知'}/3。")
        cleanup = row.get("final_failure_recovery", {})
        if row.get("recorded"):
            lines.append(f"  最终失败收臂请求{cleanup.get('requested_count', '未测')}次、后置条件验证{cleanup.get('verified_count', '未测')}次；返回码1属于正常未完成任务退出={row.get('normal_incomplete_task_SystemExit1', False)}。")
    ablation = data["component_ablations"]
    if ablation["nominal_only_common_digest_equals_full_R4"]:
        lines += ["", "本例仅名义回点与完整R4的共同决策/物理摘要相等。完整R4若未触发最终收臂，不能把该次成功归因于收臂模块；摘要相等也不等于逐2 ms全状态轨迹比特相同。"]
    if ablation["mechanism_analysis"] is not None:
        lines += ["", f"具体回点、试抬、空夹收臂与后续路线可行性证据另见{ablation['mechanism_analysis_path']}。回到名义指令不等于消除实际跟踪误差；不能把命令目标差直接解释为实测抬升量。"]
    lines += ["", "## 组件与新封存", ""]
    for row in data["components"]:
        lines.append(f"- {row['path']}：通过={row['passed']}，检查{row['check_count']}项，另含父合同{row.get('inherited_contract_count') if row.get('inherited_contract_count') is not None else '无单列计数'}。组件与合成发布测试不计为物理搬运或新布局。")
    lines.append(f"\nR4新封存：{formal_data['status']}；严格门通过={formal_data['passed']}。")
    failed_checks = formal_data.get("recorded_failed_aggregate_checks")
    lines.append("原始封存summary未通过的汇总门：" +
        ("、".join(failed_checks) if failed_checks else "无" if failed_checks is not None else "汇总尚未生成，不用运行进度替代最终结论") + "。")
    for method in ("R2", "R4"):
        if method in formal_data:
            c = formal_data[method]
            lines.append(f"{method}：完整布局{c['complete_cases']}/{c['expected_cases']}，目标成功{c['observed_successes']}/{c['expected_target_denominator']}，缺失结果{c['unexecuted_or_missing_results']}。")
    incomplete = [case for case in formal_data.get("cases", []) if case.get("result") is not None and not case["task_complete"]]
    if incomplete:
        lines += ["", "### 正式未完整案例的原始终止信息", ""]
        for case in incomplete:
            lines.append(f"- {case['label']}：完成{case.get('observed_successes') if case.get('observed_successes') is not None else '未知'}/3；terminal_failure_counts={json.dumps(case.get('terminal_failure_counts'), ensure_ascii=False)}；terminal_task_planning_categories={json.dumps(case.get('terminal_task_planning_categories'), ensure_ascii=False)}；r2_terminal_execution_abort_count={case.get('r2_terminal_execution_abort_count')}。")
            for trial in case.get("trial_failure_details", []):
                lines.append(f"  {trial['target_color']}：success={trial['success']}，failure_code={trial['failure_code']}，attempt_count={trial['attempt_count']}；原因={trial['failure_reason']}。")
    paired = formal_data.get("recorded_paired_layouts")
    if paired is not None:
        lines += ["", "### 原始配对摘要", ""]
        for pair in paired:
            lines.append(f"- {pair.get('mode')} / seed {pair.get('seed')}：R2完整={pair.get('R2_complete')}，R4完整={pair.get('R4_complete')}；相同初始布局缓存={pair.get('same_initial_layout_cache')}；共同决策、工作量和物理记录相等={pair.get('same_recorded_decisions_work_and_physics')}。")
        lines += ["", "共同物理记录改变时，需要查看实际恢复事件及final_failure_recovery。R4新增受控收臂动作可能改变物理状态与时间，不能仅据摘要不相等就归因于缓存错误；配对值和原严格判据不作改写。"]
    navigation = data.get("navigation_geometry_diagnosis", {})
    if navigation.get("available"):
        lines += ["", "### 已观察导航失败的几何诊断", "",
            f"纯几何诊断：{navigation['path']}。固定8方向出圈搜索并不完备；简单增加方向或找到第一个空闲点，不代表整条桥接线段满足原回撤条件。5 cm桥接的几何证书只是候选证据，尚不能称为A*路径、力学安全或物理执行验证，也不代表R4已修复。原R4封存失败及未晋级结论保持不变。", ""]
    lines += ["", "封存中所有失败、超时、安全停止和未执行项均保留，不更换种子直至得到期望结果。同一生成器的新布局仅支持该分布内的小样本结论，不构成域外泛化或全工况安全证明。", "",
        "## 复现与台架", "",
        f"本机全新依赖环境审计通过={data['clean_environment']['passed']}。发布包隔离源码和新venv的固定两案例验收：{data['author_side_package_smoke']['status']}；它不是全24案例重放，也不是外部独立复现。",
        "尚无硬件，未做台架或实车验证。台架先验证静态轮载与驻车，再验证固定载荷下的转向响应与制动，最后验证夹持和异常反馈；仿真阈值不能直接作为实车认证界限。", ""]
    lines += [f"R4启动脚本兼容回归通过={data['launcher_compatibility']['passed']}。此前--help被误绑定为Python解释器参数的启动失败单列保留，不计成物理任务失败。开发九项保留运行时来源；入口修正不改写先前物理结果，正式协议应绑定最终启动脚本。", ""]
    lines += ["启动失败以有效的v2捕获为准：交互式-Command调用返回1；首轮-File捕获实际返回0，capture_valid=False，原样保留但不算有效失败证据。", "",
        "发布ZIP保存冻结源码、原始结果和发布时文档快照；隔离包验收及最终完成汇总在ZIP形成后另行交付。本工具不重建该ZIP，也不声称它内部包含引用其自身ZIP哈希的最终验收报告。", ""]
    for link in data["links"]:
        if link["available"]:
            lines.append(f"- [{link['path']}](<{(ROOT / link['path']).as_posix()}>)")
    lines += ["", "原始任务来源、试抬日志、接触、轮载、滑移、掉落和恢复记录均通过机器可读汇总指向原报告。缺失测量保持未知，不补零。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-root", default=f"{BASE}/development")
    parser.add_argument("--protocol", default=f"{BASE}/paired_holdout/protocol.json")
    parser.add_argument("--components", nargs="+", default=list(DEFAULT_COMPONENTS))
    parser.add_argument("--package-reproduction", "--package-audit", dest="package_reproduction", type=Path,
        default=Path(f"{BASE}/isolated_package_acceptance_v1/reproduction_audit.json"))
    parser.add_argument("--ablation-analysis", default=f"{BASE}/development/recovery_ablation_analysis.json")
    parser.add_argument("--navigation-diagnosis", default=f"{BASE}/development/navigation_corner_diagnosis.json")
    parser.add_argument("--launcher-probe", default=f"{BASE}/components/launcher_v1.json")
    parser.add_argument("--output-summary", default=f"{BASE}/clean_runtime_summary.json")
    parser.add_argument("--output-report", default="output/research/ub4_r4_completion_report.md")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    summary_path, report_path = common.path_in_project(args.output_summary), common.path_in_project(args.output_report)
    if summary_path == report_path or summary_path.exists() or report_path.exists():
        raise FileExistsError("Use distinct NEW paths; preserve old reports, failed records and drafts")
    data = assemble(args)
    if not args.allow_incomplete and not data["all_planned_evidence_available"]:
        print(json.dumps({"written": False, "reason": "Fixed development/ablation/formal/package plan is not completed",
            "development": data["development"]["counts"], "formal_status": data["paired_holdout"]["status"],
            "package_status": data["author_side_package_smoke"]["status"]}, ensure_ascii=True))
        raise SystemExit(2)
    data["output_summary"] = common.relative(summary_path)
    text = render(data)
    serialized = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    with report_path.open("x", encoding="utf-8") as handle:
        handle.write(text)
    print(json.dumps({"written": True, "passed": data["passed"], "simulation_qualification_passed": data["simulation_qualification_passed"],
        "summary": common.relative(summary_path), "report": common.relative(report_path)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
