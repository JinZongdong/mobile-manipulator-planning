"""R5 evidence publication without recursive post-archive audit dependencies.

Start from the stable R3 payload, then explicitly preserve R4 frozen sources,
all formal outcomes and bounded development evidence. Do not import a whole
R4 release ZIP or its later self-referencing package-acceptance summary.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import stat
import zipfile

import package_ub4_r3 as stable_publisher
import package_release_r4 as preserved_R4_publisher
import validation_ub4_r5 as validation
import controlled_replay_r5 as replay_guard

ROOT = Path(__file__).resolve().parent
archive_tools = stable_publisher.archive_tools
RUNNER_SOURCE = "validation_ub4_r5.py"
R3_PROTOCOL_NAME = preserved_R4_publisher.R3_PROTOCOL_NAME
R4_PROTOCOL_NAME = validation.R4_PROTOCOL.relative_to(ROOT).as_posix()
BASE = "output/research/ub4_r5"
INTERRUPTION_LEDGER = f"{BASE}/interruption_recovery/original_interruption_ledger_v1.json"
CONTROLLED_V2_PLAN = f"{BASE}/controlled_validation_v2/replay_plan.json"
CONTROLLED_V2_PLAN_SHA256 = "b8572f8c48d6d56aee246e487498d275ac05c6a953dd4e936c647b105c96bbf0"
HISTORICAL_PREFIXES = preserved_R4_publisher.HISTORICAL_PREFIXES + (
    "output/research/ub4_r5/development/", "output/research/ub4_r5/components/",
    "output/research/ub4_r5/clean_runtime/", "output/research/ub4_r5_development/components/")
HISTORICAL_PREFIXES += ("output/research/ub4_r5/runtime_budget/",)


class _ValidationFacade:
    CANDIDATE_ALIAS = "r3"
    def __getattr__(self, name):
        return getattr(validation, name)


# Parameterize a fresh copy of the fully tested binding helper, not the frozen
# R4 module object or its source. Runtime report/certificate/driver guards are
# always delegated to the selected R5 validator's current frozen contract.
_spec = importlib.util.spec_from_file_location("_r5_publication_binding_engine", ROOT / "package_release_r4.py")
_binding_engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_binding_engine)
_binding_engine.validation = _ValidationFacade()
_binding_engine.RUNNER_SOURCE = RUNNER_SOURCE


def registered_evidence_bindings(protocol_name, read, digest, exists):
    caches, opaque = _binding_engine.registered_evidence_bindings(protocol_name, read, digest, exists)
    directory = PurePosixPath(archive_tools.normalized_relative(protocol_name)).parent
    protocol = read(protocol_name)
    for row in read((directory / "summary.json").as_posix())["cases"]:
        prefix = (directory / "cases" / row["spec"]["label"]).as_posix()
        if not row.get("report_present") or prefix + ".json" in opaque:
            continue
        raw = read(prefix + ".json")
        if row.get("R5_annotation_valid") is True and row.get("navigation_recovery") != raw.get("ub4_r5_navigation_recovery"):
            raise ValueError("Result annotation differs from the raw R5 navigation evidence")
        if row.get("R5_annotation_valid") is True and row.get("refined_exit_execution") != (raw.get("planning") or {}).get("refined_exit_execution"):
            raise ValueError("Result annotation differs from the raw protected-exit execution evidence")
        if row.get("R5_annotation_valid") is not True and not (
                row.get("passed") is False and row.get("R5_annotation_valid") is False and row.get("R5_annotation_error")):
            raise ValueError("Invalid R5 annotation must remain an explicitly failed result with its error")
        if row.get("passed"):
            identity = raw.get("r3_validation_identity", {})
            module = str(identity.get("implementation_file", "")).replace("\\", "/").rsplit("/", 1)[-1]
            expected = protocol["implementation_mapping"][row["spec"]["implementation"]] + ".py"
            if row.get("R5_annotation_valid") is not True or module != expected:
                raise ValueError("Passing R5 result is not bound to the actual R4/R5 module and complete annotation")
    return caches, opaque


def runtime_budget_record(protocol_name, read):
    """Recompute a separate timing gate, without rewriting native qualification."""
    directory = PurePosixPath(archive_tools.normalized_relative(protocol_name)).parent
    protocol = read(protocol_name)
    try:
        summary = read((directory / "summary.json").as_posix())
    except (FileNotFoundError, KeyError):
        summary = None
    progress = read((directory / "progress.json").as_posix()) if summary is None else None
    rows = (summary or {}).get("cases", (progress or {}).get("rows", []))
    by_label = {row["spec"]["label"]: row for row in rows}
    budget = protocol.get("timeout_s_per_case")
    budget_valid = isinstance(budget, (int, float)) and not isinstance(budget, bool) and math.isfinite(budget) and budget > 0
    cases = []
    for spec in protocol["cases"]:
        row = by_label.get(spec["label"], {})
        wall = row.get("wall_s")
        known = budget_valid and isinstance(wall, (int, float)) and not isinstance(wall, bool) and math.isfinite(wall) and wall >= 0
        cases.append({"label": spec["label"], "implementation": spec["implementation"],
            "native_passed": row.get("passed"), "recorded_wall_s": wall if known else None,
            "strict_wall_status": "PASS" if known and wall <= budget else "FAIL" if known else "UNKNOWN",
            "strict_wall_budget_pass": bool(known and wall <= budget)})
    candidate = [row for row in cases if row["implementation"] == "r3"]
    expected_candidate = sum(spec["implementation"] == "r3" for spec in protocol["cases"])
    candidate_passed = bool(candidate) and len(candidate) == expected_candidate and all(row["strict_wall_budget_pass"] for row in candidate)
    return {"role": "independent_unadjusted_wall_contract_not_edit_of_frozen_native_summary",
        "protocol_budget_s": budget, "original_native_qualification_passed": (summary or {}).get("passed"),
        "all_registered_unadjusted_wall_passed": len(cases) == len(protocol["cases"]) and bool(cases) and all(row["strict_wall_budget_pass"] for row in cases),
        "candidate_strict_wall_qualification_passed": candidate_passed,
        "combined_native_and_strict_wall_candidate_qualification_passed": (summary or {}).get("passed") is True and candidate_passed,
        "over_budget_labels": [row["label"] for row in cases if row["strict_wall_status"] == "FAIL"],
        "unknown_wall_labels": [row["label"] for row in cases if row["strict_wall_status"] == "UNKNOWN"],
        "sleep_or_suspend_time_subtracted": False, "cases": cases}


def _recorded_native_bindings(protocol_name, protocol, spec, row, role, read, digest, exists, *, case_directory=None):
    """Validate an actually persisted native row, never invent its completion."""
    directory = PurePosixPath(protocol_name).parent
    case_directory = PurePosixPath(archive_tools.normalized_relative(case_directory)) if case_directory is not None else directory / "cases"
    prefix = (case_directory / spec["label"]).as_posix()
    protocol_digest = digest(protocol_name)
    if (row.get("spec") != spec or read(prefix + ".result.json") != row or
            row.get("protocol_sha256") != protocol_digest or digest(prefix + ".log") != row.get("log_sha256")):
        raise ValueError("Recorded partial-original native result/log/spec differs")
    started = read(prefix + ".started.json")
    if (started.get("spec") != spec or started.get("role") != role or
            started.get("protocol_sha256") != protocol_digest or started.get("source_sha256") != protocol["source_sha256"] or
            started.get("run_token") != row.get("run_token") or started.get("launcher_pid") != row.get("launcher_pid")):
        raise ValueError("Recorded partial-original startup is not the frozen invocation")
    handshake_name = prefix + ".handshake.json"
    if row.get("handshake_sha256"):
        handshake = read(handshake_name)
        if (digest(handshake_name) != row["handshake_sha256"] or handshake != row.get("worker_handshake") or
                started.get("handshake_path") != handshake_name or row.get("worker_pid") != handshake.get("worker_pid")):
            raise ValueError("Recorded partial-original handshake changed")
    elif row.get("passed"):
        raise ValueError("Passing partial-original record cannot lack a handshake")
    caches, opaque = {}, set()
    layout = row.get("initial_layout_cache") or {}
    if layout.get("present"):
        name = archive_tools.normalized_relative(layout["relative_path"])
        if digest(name) != layout.get("sha256"):
            raise ValueError("Recorded partial-original initial layout changed")
        caches[name] = layout["sha256"]
    raw_name = prefix + ".json"
    if bool(row.get("report_present")) != exists(raw_name):
        raise ValueError("Recorded partial-original report presence changed")
    if not row.get("report_present"):
        if row.get("passed"):
            raise ValueError("A passing original record cannot lack its raw report")
        return caches, opaque
    if digest(raw_name) != row.get("report_sha256"):
        raise ValueError("Recorded partial-original report bytes changed")
    try:
        raw = read(raw_name)
        if not isinstance(raw, dict):
            raise ValueError("Raw original report must be an object")
    except (ValueError, TypeError):
        if row.get("passed") or not row.get("invalid_report_error"):
            raise
        opaque.add(raw_name)
        return caches, opaque
    for key, payload in (("semantic_sha256", validation.semantic_payload(raw)),
                         ("decision_physics_sha256", validation.decision_physics_payload(raw))):
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        if key in row and row[key] != expected:
            raise ValueError("Recorded partial-original derived digest differs from raw")
    if "summary" in row and row["summary"] != raw.get("summary"):
        raise ValueError("Recorded partial-original raw summary differs")
    if row.get("R5_annotation_valid") is True and (
            row.get("navigation_recovery") != raw.get("ub4_r5_navigation_recovery") or
            row.get("refined_exit_execution") != (raw.get("planning") or {}).get("refined_exit_execution")):
        raise ValueError("Recorded partial-original navigation annotation differs")
    identity = raw.get("r3_validation_identity") or {}
    handshake = row.get("worker_handshake") or {}
    if not isinstance(identity, dict) or not isinstance(handshake, dict):
        raise ValueError("Every parseable native report requires object-shaped startup/final identity")
    expected = {"role": role, "protocol_sha256": protocol_digest,
        **{key: spec.get(key, default) for key, default in (("implementation", None), ("seed", None), ("mode", None),
            ("single", False), ("label", None), ("hash_seed", 0), ("query_delay_ms", 0.))}}
    binding = validation.engine.worker_binding_checks(handshake, identity, expected=expected,
        run_token=row.get("run_token"), launcher_pid=row.get("launcher_pid"), handshake_digest=row.get("handshake_sha256"),
        runner_digest=protocol["source_sha256"][RUNNER_SOURCE])
    binding.pop("startup_runner_and_environment")
    module = str(identity.get("implementation_file", "")).replace("\\", "/").rsplit("/", 1)[-1]
    # A real baseline task failure is allowed, but its raw final report must
    # still be the same fixed invocation. Native.checks cannot attest itself.
    if (not all(binding.values()) or module != validation.IMPLEMENTATION_MAPPING[spec["implementation"]] + ".py" or
            handshake.get("validation_runner_sha256") != protocol["source_sha256"][RUNNER_SOURCE] or
            identity.get("initial_layout_cache") != layout or raw.get("seed") != spec["seed"]):
        raise ValueError("Native final identity/seed/module does not bind to its actual startup, including failed tasks")
    recomputed = validation.report_checks(raw, spec["mode"], 3, spec["implementation"])
    source_checks = ("requested_perception_mode", "requested_transport_mode", "actual_R5_candidate_or_R4_baseline_release",
                     "R4_both_declared_recovery_components_active")
    if any(key not in recomputed or (row.get("checks") or {}).get(key) is not recomputed[key] for key in source_checks):
        raise ValueError("Native non-task mode/release checks do not recompute from raw, including failed tasks")
    if row.get("passed"):
        if (row.get("returncode") != 0 or row.get("timed_out") is not False or
                row.get("source_unchanged") is not True or row.get("report_processing_valid") is not True or
                row.get("task_complete") is not True or row.get("safety_checks_passed") is not True or
                row.get("cleanup_unconfirmed") or row.get("R5_annotation_valid") is not True or
                not all(recomputed.values())):
            raise ValueError("Passing partial-original record fails frozen source/process/report checks")
    return caches, opaque


def interrupted_original_bindings(protocol_name, ledger_name, read, digest, exists, all_names=None):
    """Bind a typed sealed interruption; no synthetic native row or summary."""
    protocol_name = archive_tools.normalized_relative(protocol_name)
    ledger_name = archive_tools.normalized_relative(ledger_name)
    protocol, ledger = read(protocol_name), read(ledger_name)
    directory = PurePosixPath(protocol_name).parent
    progress_name = (directory / "progress.json").as_posix()
    progress = read(progress_name)
    original = ledger.get("original_protocol", {})
    graph = ledger.get("original_artifact_graph", {})
    files = graph.get("artifact_sha256", {})
    prefix = directory.as_posix() + "/"
    if (original != {"path": protocol_name, "sha256": digest(protocol_name)} or
            ledger.get("original_progress_complete") is not False or ledger.get("original_final_summary_present") is not False or
            progress.get("complete") is not False or exists((directory / "summary.json").as_posix()) or
            not files or any(not name.startswith(prefix) or not exists(name) or digest(name) != value for name, value in files.items()) or
            len(files) != graph.get("artifact_count") or replay_guard.object_sha(files) != graph.get("artifact_graph_sha256")):
        raise ValueError("Sealed original interruption graph/protocol/incomplete status changed")
    if all_names is not None and {name for name in all_names if name.startswith(prefix)} != set(files):
        raise ValueError("Original partial graph must include every original formal artifact, not a subset")
    snapshot = ledger.get("snapshot_progress", {})
    if (snapshot.get("byte_identical_to_original") is not True or snapshot.get("sha256") != digest(progress_name) or
            digest(snapshot.get("path", "")) != digest(progress_name)):
        raise ValueError("Sealed progress snapshot is not byte-identical to the unedited original")
    statuses = ledger.get("case_statuses")
    specs = protocol.get("cases", [])
    rows = progress.get("rows", [])
    process_observation = ledger.get("owned_process_observation", {})
    if (ledger.get("role") != "externally_observed_interruption_not_native_result_or_requalification" or
            ledger.get("original_registered_case_count") != 24 or ledger.get("original_native_result_count") != len(rows) or
            ledger.get("original_evidence_unchanged_during_capture") is not True or
            ledger.get("no_original_file_modified") is not True or ledger.get("qualification_or_promotion_claimed") is not False or
            process_observation.get("status") != "known" or process_observation.get("query_succeeded") is not True or
            process_observation.get("observed_count") != 0 or process_observation.get("processes") != [] or
            process_observation.get("absence_is_not_a_historical_exitcode_or_cause") is not True):
        raise ValueError("Typed interruption capture must preserve unknown native facts and a valid later process-absence observation")
    if (not isinstance(statuses, list) or len(statuses) != len(specs) or len(specs) != 24 or
            [item.get("spec") for item in statuses] != specs or
            [row.get("spec") for row in rows] != specs[:len(rows)] or
            progress.get("protocol_sha256") != digest(protocol_name) or progress.get("role") != protocol.get("role")):
        raise ValueError("Typed interruption ledger must account for all24 original cases in exact order")
    cache_bindings, opaque, counts = {}, set(), {"completed_native": 0, "interrupted_without_final_native_result": 0, "not_started": 0}
    for index, item in enumerate(statuses):
        spec, kind = item["spec"], item.get("status")
        native_prefix = (directory / "cases" / spec["label"]).as_posix()
        paths = item.get("evidence_paths", {})
        if kind not in counts:
            raise ValueError("Unknown typed original case status")
        counts[kind] += 1
        if kind == "completed_native":
            if index >= len(rows) or item.get("native_result_is_original") is not True:
                raise ValueError("Typed completed status cannot manufacture a missing native result")
            row = rows[index]
            expected_paths = {key: native_prefix + suffix for key, suffix in
                (("result", ".result.json"), ("started", ".started.json"), ("handshake", ".handshake.json"), ("log", ".log"))}
            if row.get("report_present"):
                expected_paths["report"] = native_prefix + ".json"
            if paths != expected_paths:
                raise ValueError("Typed completed evidence paths are not the original native artifacts")
            caches, failed = _recorded_native_bindings(protocol_name, protocol, spec, row, progress["role"], read, digest, exists)
            cache_bindings.update(caches)
            opaque.update(failed)
        elif kind == "interrupted_without_final_native_result":
            unknown_fields = {"native_exitcode", "native_returncode", "native_wall_s", "native_finished_at", "native_source_after",
                "native_source_unchanged", "final_state", "final_successes", "native_passed", "failure_cause"}
            if (index != len(rows) or paths != {key: native_prefix + suffix for key, suffix in
                    (("started", ".started.json"), ("handshake", ".handshake.json"), ("log", ".log"))} or
                    exists(native_prefix + ".result.json") or exists(native_prefix + ".json") or
                    set(item.get("native_unknowns", {})) != unknown_fields or
                    any(value is not None for value in item["native_unknowns"].values())):
                raise ValueError("Interrupted native facts must remain unknown and missing, never fabricated")
            started, handshake = read(paths["started"]), read(paths["handshake"])
            expected_binding = {"role": protocol["role"], "protocol_sha256": digest(protocol_name), **spec}
            if (started.get("spec") != spec or started.get("source_sha256") != protocol["source_sha256"] or
                    started.get("protocol_sha256") != digest(protocol_name) or started.get("role") != protocol["role"] or
                    handshake.get("run_token") != started.get("run_token") or handshake.get("binding") != expected_binding or
                    handshake.get("validation_runner_sha256") != protocol["source_sha256"][RUNNER_SOURCE] or
                    started.get("handshake_path") != paths["handshake"] or not (
                        handshake.get("worker_pid") == started.get("launcher_pid") or
                        handshake.get("worker_parent_pid") == started.get("launcher_pid"))):
                raise ValueError("Interrupted startup/handshake must still bind the original invocation")
        else:
            if (index <= len(rows) or paths or any(exists(native_prefix + suffix) for suffix in
                    (".started.json", ".handshake.json", ".log", ".json", ".result.json"))):
                raise ValueError("Never-started cases cannot contain hidden or synthetic original outputs")
    if counts["completed_native"] != len(rows) or counts["interrupted_without_final_native_result"] != 1:
        raise ValueError("Typed interruption must preserve every recorded row and exactly one opened interruption")
    completed = ledger.get("completed_cases", [])
    if len(completed) != len(rows):
        raise ValueError("Captured completed-original copy must include every original native record")
    for saved, row in zip(completed, rows):
        if saved.get("spec") != row["spec"] or saved.get("native_result") != row or saved.get("native_passed_unchanged") is not row.get("passed"):
            raise ValueError("Captured native rows cannot differ from original persisted native bytes")
        for info in saved.get("evidence_files", {}).values():
            if not exists(info["path"]) or digest(info["path"]) != info.get("sha256"):
                raise ValueError("Captured native evidence-file reference changed")
    interrupted_case = ledger.get("interrupted_case", {})
    interrupted_status = statuses[len(rows)]
    if (interrupted_case.get("spec") != interrupted_status["spec"] or interrupted_case.get("is_native_result") is not False or
            any(interrupted_case.get(key) is not None for key in interrupted_status["native_unknowns"])):
        raise ValueError("Captured interruption detail cannot invent a native terminal field")
    return {"status": "sealed_interrupted_original_not_completed", "protocol": protocol_name,
        "ledger": ledger_name, "ledger_sha256": digest(ledger_name), "counts": counts,
        "original_native_complete": False, "original_native_qualification_passed": None,
        "effective_original_run_qualification_passed": False,
        "original_artifact_graph_sha256": graph["artifact_graph_sha256"], "original_artifact_count": graph["artifact_count"],
        "cache_bindings": cache_bindings, "opaque_formal_invalid_reports": sorted(opaque), "original_results_not_reclassified": True}


def controlled_replay_bindings(plan_name, read, digest, exists, *, version2=False, all_names=None):
    """Verify the second registered execution, without requalifying the first."""
    guard = importlib.import_module("controlled_validation_r5_v2") if version2 else replay_guard
    plan_name = archive_tools.normalized_relative(plan_name)
    directory = PurePosixPath(plan_name).parent
    plan = read(plan_name)
    protocol_name = archive_tools.normalized_relative(plan["reference_protocol"])
    protocol = read(protocol_name)
    if (plan.get("role") != guard.ROLE or plan.get("cases") != protocol.get("cases") or
        plan.get("expected_case_count") != 24 or len(plan["cases"]) != 24 or
        plan.get("reference_protocol_sha256") != digest(protocol_name) or
        plan.get("original_source_sha256") != protocol.get("source_sha256") or
        plan.get("wall_budget_s_per_case") != 1800 or plan.get("native_timeout_s_per_case") != 1800):
        raise ValueError("Controlled replay must preserve the exact original24 protocol, sources and wall budget")
    for name, value in plan.get("guard_source_sha256", {}).items():
        if digest(name) != value:
            raise ValueError("Controlled replay supervisor source changed")
    if set(plan.get("guard_source_sha256", {})) != set(guard.GUARD_FILES):
        raise ValueError("Controlled replay supervisor closure is incomplete")
    mock = read(plan["guard_mock_result"])
    if (digest(plan["guard_mock_result"]) != plan["guard_mock_result_sha256"] or mock.get("passed") is not True or
        mock.get("guard_source_sha256") != plan["guard_source_sha256"]):
        raise ValueError("Controlled replay mock identity is not the prepared version")
    original_graph = plan.get("reference_original_artifact_sha256", {})
    if (not original_graph or len(original_graph) != plan.get("reference_original_formal_artifact_count") or
        replay_guard.object_sha(original_graph) != plan.get("reference_original_formal_artifact_graph_sha256") or
        any(not exists(name) or digest(name) != value for name, value in original_graph.items())):
        raise ValueError("Controlled replay does not preserve the complete original formal graph")
    partial = None
    bound_by_seed = {}
    if version2:
        if digest(plan_name) != CONTROLLED_V2_PLAN_SHA256:
            raise ValueError("Controlled v2 plan bytes differ from the preregistered published identity")
        original_members = None if all_names is None else [name for name in all_names
            if name.startswith(PurePosixPath(protocol_name).parent.as_posix() + "/")]
        partial = guard.partial_original_bindings(plan, read, digest, exists, original_members)
        if not partial.get("passed") or not all(guard.layout_identity_checks(plan, partial).values()):
            raise ValueError("Controlled v2 does not bind the typed incomplete original and mixed input partition")
        interrupted_original_bindings(protocol_name, plan["original_interruption_ledger"], read, digest, exists, all_names)
        bound_by_seed = dict(partial["original_cache_sha256_by_seed"])
        pins = plan.get("preflight_input_sha256", {})
        if not pins or any(not exists(name) or digest(name) != value for name, value in pins.items()):
            raise ValueError("Controlled v2 preflight evidence changed")
        preflight = guard.preflight_contract_checks(read(plan["old_guard_mock_result"]), mock,
            read(plan["infrastructure_probe"]), read(plan["runtime_audit"]), plan["guard_source_sha256"],
            digest(plan["infrastructure_probe_source"]),
            {name: digest(name) for name in plan["infrastructure_probe_support_source_sha256"]})
        if (not all(preflight.values()) or plan.get("initial_warm_seed_count") != 6 or plan.get("initial_cold_seed_count") != 6):
            raise ValueError("Controlled v2 preflight scopes, exact old/new probes or six-warm/six-cold condition differ")
        if plan.get("original_native_complete") is not False or plan.get("original_native_summary_passed") is not None:
            raise ValueError("Controlled v2 cannot invent original native completion or qualification")
    if plan.get("runtime_audit") and digest(plan["runtime_audit"]) != plan.get("runtime_audit_sha256"):
        raise ValueError("Controlled replay's original timing failure audit changed")
    condition = plan.get("power_condition", {})
    if (condition.get("user_attested") is not True or condition.get("power_plan_or_display_settings_changed") is not False or
        condition.get("manual_sleep_prevented") is not False):
        raise ValueError("Replay power condition must remain explicit user attestation, not a sensor or persistent-policy claim")
    progress, summary = read((directory / "progress.json").as_posix()), read((directory / "summary.json").as_posix())
    rows = summary.get("cases", [])
    if (progress.get("rows") != rows or progress.get("role") != guard.ROLE or summary.get("role") != guard.ROLE or
        summary.get("reference_protocol_sha256") != digest(protocol_name) or
        progress.get("reference_protocol_sha256") != digest(protocol_name) or
        summary.get("replay_plan_sha256") != digest(plan_name) or progress.get("replay_plan_sha256") != digest(plan_name) or
        summary.get("reference_original_formal_artifact_graph_sha256") != plan["reference_original_formal_artifact_graph_sha256"] or
        summary.get("reference_original_formal_artifact_count") != plan["reference_original_formal_artifact_count"] or
        [row.get("spec") for row in rows] != plan["cases"][:len(rows)] or len(rows) > 24):
        raise ValueError("Controlled replay plan, order, progress and summary disagree")
    native_rows, caches = [], {}
    for index, row in enumerate(rows):
        spec, label = plan["cases"][index], row["spec"]["label"]
        prefix = (directory / "outer" / label).as_posix()
        native_prefix = (directory / "cases" / label).as_posix()
        if read(prefix + ".outer.result.json") != row:
            raise ValueError("Controlled supervision result differs from progress/summary")
        if not exists(prefix + ".wrapper.log"):
            raise ValueError("Controlled wrapper stdout/stderr log is missing")
        request = read(prefix + ".request.json")
        if (request.get("spec") != spec or request.get("plan_sha256") != digest(plan_name) or
            request.get("guard_sha256") != plan["guard_source_sha256"] or
            request.get("reference_protocol_sha256") != digest(protocol_name)):
            raise ValueError("Controlled launch request is not this prepared case")
        handshake_name, complete_name = prefix + ".wrapper.handshake.json", prefix + ".wrapper.complete.json"
        handshake = read(handshake_name) if exists(handshake_name) else None
        completion = read(complete_name) if exists(complete_name) else None
        handshake = handshake or {}
        completion = completion or {}
        monitor = row.get("outer_supervision", {})
        binding = guard.wrapper_binding_checks(handshake, completion, request, monitor.get("launcher_pid"),
            python_executable=handshake.get("python_executable"), python_prefix=handshake.get("python_prefix"))
        if row.get("wrapper_binding_checks") != binding:
            raise ValueError("Controlled wrapper binding checks cannot be forged")
        if row.get("wrapper_handshake_sha256") and digest(handshake_name) != row["wrapper_handshake_sha256"]:
            raise ValueError("Controlled wrapper handshake bytes changed")
        if row.get("wrapper_completion_sha256") and digest(complete_name) != row["wrapper_completion_sha256"]:
            raise ValueError("Controlled wrapper completion bytes changed")
        elapsed = monitor.get("elapsed_s")
        strict = (isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and math.isfinite(elapsed) and
            0 <= elapsed <= 1800 and monitor.get("budget_s") == 1800 and monitor.get("exception") is None and monitor.get("outer_timed_out") is False)
        if monitor.get("strict_wall_passed") is not strict or row.get("strict_wall_passed") is not strict:
            raise ValueError("Controlled strict wall gate differs from unadjusted outer elapsed")
        native_name = native_prefix + ".result.json"
        native = read(native_name) if exists(native_name) else None
        file_identity = bool(native and native.get("spec") == spec and native.get("protocol_sha256") == digest(protocol_name) and
            completion.get("native_result_sha256") == digest(native_name))
        identity = file_identity
        if native is not None:
            native_rows.append(native)
            if (row.get("native_result_relative_path") != "cases/" + label + ".result.json" or
                row.get("native_result_sha256") != digest(native_name) or row.get("native_passed") is not native.get("passed") or
                row.get("native_wall_s") != native.get("wall_s")):
                raise ValueError("Controlled outer row does not preserve native result bytes and facts")
            started = read(native_prefix + ".started.json")
            if (started.get("spec") != spec or started.get("source_sha256") != protocol["source_sha256"] or
                started.get("protocol_sha256") != digest(protocol_name) or digest(native_prefix + ".log") != native.get("log_sha256")):
                raise ValueError("Controlled native startup/source/log binding failed")
            raw_name = native_prefix + ".json"
            if native.get("report_present") is True:
                if digest(raw_name) != native.get("report_sha256"):
                    raise ValueError("Controlled native report bytes changed")
                raw = read(raw_name)
                if raw.get("summary") != native.get("summary"):
                    raise ValueError("Controlled raw summary differs from native result")
                for key, payload in (("semantic_sha256", validation.semantic_payload(raw)), ("decision_physics_sha256", validation.decision_physics_payload(raw))):
                    expected = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
                    if key in native and native[key] != expected:
                        raise ValueError("Controlled recorded digest differs from raw report")
                native_handshake_name = native_prefix + ".handshake.json"
                native_handshake = read(native_handshake_name)
                if (native_handshake != native.get("worker_handshake") or digest(native_handshake_name) != native.get("handshake_sha256") or
                    started.get("handshake_path") != native_handshake_name):
                    raise ValueError("Controlled native handshake bytes/path changed")
                expected_binding = {"role": guard.ROLE, "protocol_sha256": digest(protocol_name),
                    **{key: spec.get(key, default) for key, default in (("implementation", None), ("seed", None), ("mode", None),
                        ("single", False), ("label", None), ("hash_seed", 0), ("query_delay_ms", 0.))}}
                bound = validation.engine.worker_binding_checks(native_handshake, raw.get("r3_validation_identity"), expected=expected_binding,
                    run_token=native.get("run_token"), launcher_pid=native.get("launcher_pid"), handshake_digest=native.get("handshake_sha256"),
                    runner_digest=protocol["source_sha256"][RUNNER_SOURCE])
                bound.pop("startup_runner_and_environment")
                actual_module = str((raw.get("r3_validation_identity") or {}).get("implementation_file", "")).replace("\\", "/").rsplit("/", 1)[-1]
                identity &= (all(bound.values()) and raw.get("seed") == spec["seed"] and
                    actual_module == validation.IMPLEMENTATION_MAPPING[spec["implementation"]] + ".py" and
                    native_handshake.get("validation_runner_sha256") == protocol["source_sha256"][RUNNER_SOURCE])
                if native.get("passed") is True and not all(validation.report_checks(raw, spec["mode"], 3, spec["implementation"]).values()):
                    raise ValueError("Passing controlled native report fails its frozen contract")
                if native.get("R5_annotation_valid") is True and (native.get("navigation_recovery") != raw.get("ub4_r5_navigation_recovery") or
                    native.get("refined_exit_execution") != (raw.get("planning") or {}).get("refined_exit_execution")):
                    raise ValueError("Controlled native telemetry annotation differs from raw")
            layout = native.get("initial_layout_cache") or {}
            if layout.get("present"):
                name = archive_tools.normalized_relative(layout["relative_path"])
                if digest(name) != layout["sha256"] or (not version2 and
                        layout["sha256"] != plan["initial_layout_inputs"][index]["expected_layout_cache_sha256"]):
                    raise ValueError("Controlled warm input differs from original actual layout")
                caches[name] = layout["sha256"]
        cache_valid = True
        if version2:
            before, after = row.get("layout_before") or {}, row.get("layout_after") or {}
            start_matches = native is not None and before == read(native_prefix + ".started.json").get("layout_cache_before")
            cache_valid = start_matches and guard.check_layout_before(spec, before, bound_by_seed) and guard.bind_layout_after(spec, after, native, bound_by_seed)
            condition = "warm_restore" if before.get("present") else "cold_generation_in_worker_budget"
            if (row.get("mixed_cache_input_binding_passed") is not cache_valid or
                    row.get("bound_layout_cache_sha256") != bound_by_seed.get(str(spec["seed"])) or
                    row.get("cache_execution_condition") != condition or
                    row.get("prelaunch_cache_matches_native_start") is not start_matches):
                raise ValueError("Controlled v2 mixed/cold layout binding does not recompute")
            exposure = "repeat_completed_native" if index < 11 else "repeat_interrupted_native" if index == 11 else "first_native_execution_of_fixed_protocol_case"
            if row.get("execution_exposure_kind") != exposure:
                raise ValueError("Controlled v2 cannot relabel repeated or first-execution slots")
        native_checks = guard.native_supervision_checks(native, completion)
        if row.get("native_supervision_checks") != native_checks:
            raise ValueError("Controlled native supervision checks differ from the bound native process")
        supervision = bool(identity and all(native_checks.values()) and not row.get("metadata_errors") and cache_valid and
            monitor.get("launcher_returncode") == 0 and all(binding.values()) and row.get("cleanup_confirmed") is True and
            row.get("source_and_guard_unchanged") is True)
        if (row.get("native_result_identity") is not file_identity or row.get("supervision_passed") is not supervision or
            row.get("passed") is not (row.get("native_passed") is True and strict and supervision)):
            raise ValueError("Controlled process, strict wall and native facts must remain distinct")
    complete = len(rows) == 24
    aggregate = validation.aggregate({**protocol, "role": guard.ROLE}, native_rows, {"passed": True}) if len(native_rows) == 24 else None
    if summary.get("frozen_native_aggregate") != aggregate:
        # created_at is postprocessing time, not evidence identity.
        actual = {key: value for key, value in (summary.get("frozen_native_aggregate") or {}).items() if key != "created_at"}
        expected = {key: value for key, value in (aggregate or {}).items() if key != "created_at"}
        if actual != expected:
            raise ValueError("Controlled native aggregate does not recompute from all preserved native cases")
    awake = summary.get("keep_awake", {})
    checks = {"all_fixed24_completed_in_original_order": complete,
        "all_native_cases_passed": len(native_rows) == 24 and all(row.get("passed") is True for row in native_rows),
        "all_strict_outer_wall_cases_passed": complete and all(row.get("strict_wall_passed") is True for row in rows),
        "all_case_identity_and_cleanup_passed": complete and all(row.get("supervision_passed") is True for row in rows),
        "temporary_OS_request_and_clear_acknowledged": awake.get("request_succeeded") is True and awake.get("clear_succeeded") is True and awake.get("same_thread_clear") is True,
        "original_frozen_aggregate_acceptance": bool(aggregate and aggregate.get("passed") is True),
        "original_evidence_and_supervisor_identity_unchanged": True}
    candidate_checks = {key: value for key, value in checks.items() if key != "all_native_cases_passed"}
    candidates = [row for row in rows if row["spec"]["implementation"] == "r3"]
    candidate_checks["all_R5_strict_wall_cases_passed"] = len(candidates) == 12 and all(row.get("strict_wall_passed") is True for row in candidates)
    if version2:
        candidate_checks = guard.controlled_qualification_checks(plan, rows, aggregate, awake, True, bound_by_seed)
        checks = {**candidate_checks, "all_native_cases_passed": len(native_rows) == 24 and all(row.get("passed") is True for row in native_rows)}
    counts = {"expected_case_count": 24, "completed_case_count": len(rows), "native_result_count": len(native_rows),
        "native_passed_count": sum(row.get("passed") is True for row in native_rows),
        "strict_wall_passed_count": sum(row.get("strict_wall_passed") is True for row in rows),
        "R5_strict_wall_expected_case_count": 12, "R5_strict_wall_passed_count": sum(row.get("strict_wall_passed") is True for row in candidates),
        "supervision_passed_count": sum(row.get("supervision_passed") is True for row in rows),
        "strict_case_passed_count": sum(row.get("passed") is True for row in rows)}
    if version2:
        counts.pop("R5_strict_wall_expected_case_count")
        counts.pop("R5_strict_wall_passed_count")
        if (summary.get("mixed_cache_binding") != guard.mixed_cache_summary(bound_by_seed, rows) or
                progress.get("bound_layout_cache_sha256_by_seed") != bound_by_seed or
                summary.get("original_native_complete") is not False or
                summary.get("original_native_qualification_passed") is not None or
                summary.get("original_strict_wall_gate_observed_failure") is not True):
            raise ValueError("Controlled v2 mixed cache summary or original unknown status changed")
    if (summary.get("checks") != checks or summary.get("passed") is not all(checks.values()) or
        summary.get("candidate_controlled_qualification_checks") != candidate_checks or
        summary.get("candidate_controlled_qualification_passed") is not all(candidate_checks.values()) or progress.get("complete") is not complete or
        any(summary.get(key) != value for key, value in counts.items()) or progress.get("keep_awake") != awake):
        raise ValueError("Controlled qualification must follow all24 supervision/wall plus frozen candidate acceptance, not baseline task success alone")
    result = {"plan": plan_name, "reference_protocol_sha256": digest(protocol_name), "complete": complete,
        "reference_original_formal_artifact_graph_sha256": plan["reference_original_formal_artifact_graph_sha256"],
        "reference_original_formal_artifact_count": plan["reference_original_formal_artifact_count"],
        "all24_total_passed_observation": summary["passed"], "candidate_controlled_qualification_passed": summary["candidate_controlled_qualification_passed"],
        "original_run_not_requalified": True, "new_independent_layout_count": 0,
        "native_passed_count": sum(row.get("passed") is True for row in native_rows),
        "strict_wall_passed_count": sum(row.get("strict_wall_passed") is True for row in rows),
        "supervision_passed_count": sum(row.get("supervision_passed") is True for row in rows),
        "completed_case_count": len(rows), "layout_bindings": caches}
    if version2:
        result.update({"validation_schema_version": 2, "role": guard.ROLE,
            "plan_sha256": digest(plan_name),
            "original_native_complete": False, "original_native_qualification_passed": None,
            "original_interruption_ledger": plan["original_interruption_ledger"],
            "mixed_cache_binding": summary["mixed_cache_binding"], "full_warm_replay": False,
            "execution_scope": {"repeat_completed_original_slots": 11, "repeat_interrupted_slot": 1,
                "first_execution_registered_slots": 12, "new_independent_layout_count": 0}})
    return result


def controlled_validation_v2_bindings(plan_name, read, digest, exists, all_names=None):
    return controlled_replay_bindings(plan_name, read, digest, exists, version2=True, all_names=all_names)


def published_warm_replay_bindings(plan_name, read, digest, exists, expected_plan_sha256):
    """Pure cross-environment verification of a package-external full replay."""
    warm = importlib.import_module("replay_published_fixed24_r5")
    plan_name = archive_tools.normalized_relative(plan_name)
    directory = PurePosixPath(plan_name).parent
    plan = read(plan_name)
    manifest, protocol = read("PACKAGE_MANIFEST.json"), read(plan["reference_protocol"])
    if (not expected_plan_sha256 or digest(plan_name) != expected_plan_sha256 or plan.get("role") != warm.ROLE or
            plan.get("cases") != protocol.get("cases") or len(plan.get("cases", [])) != 24 or
            plan.get("original_source_sha256") != protocol.get("source_sha256") or
            plan.get("reference_protocol_sha256") != digest(plan["reference_protocol"]) or
            plan.get("wall_budget_s_per_case") != 1800 or plan.get("native_timeout_s_per_case") != 1800 or
            plan.get("full_warm_replay") is not True or plan.get("new_independent_layout_count") != 0 or
            plan.get("new_test_seeds_sampled") is not False or plan.get("external_independent_reproduction_completed") is not False or
            digest("PACKAGE_MANIFEST.json") != plan.get("package_manifest_sha256")):
        raise ValueError("Published warm replay must preserve exact plan bytes, original24 and manifest identity")
    sources = plan.get("guard_source_sha256", {})
    payload = manifest.get("files", {})
    if not payload or any(not exists(name) or digest(name) != info.get("sha256") for name, info in payload.items()):
        raise ValueError("Published warm replay payload/model/source bytes no longer match the verified manifest")
    if (set(sources) != set(warm.GUARD_FILES) or any(not exists(name) or digest(name) != value for name, value in sources.items()) or
            any(sources.get(name) != value for name, value in warm.REVIEWED_SOURCE.items())):
        raise ValueError("Published warm replay supervisor/test/reproducer sources differ")
    reference_plan = manifest["controlled_fixed24_replay"]["plan"]
    reference = controlled_validation_v2_bindings(reference_plan, read, digest, exists, set(manifest["files"]) | {"PACKAGE_MANIFEST.json"})
    reference_summary_name = str(PurePosixPath(reference_plan).parent / "summary.json")
    reference_summary = read(reference_summary_name)
    reference_caches = {}
    for old in reference_summary["frozen_native_aggregate"]["cases"]:
        layout = old["initial_layout_cache"]
        seed = str(old["spec"]["seed"])
        value = {"relative_path": layout["relative_path"], "sha256": layout["sha256"]}
        if seed in reference_caches and reference_caches[seed] != value:
            raise ValueError("Published paired reference layouts differ")
        reference_caches[seed] = value
    if (not reference.get("complete") or plan.get("reference_controlled_plan") != reference_plan or
            plan.get("reference_controlled_summary") != reference_summary_name or
            plan.get("reference_controlled_summary_sha256") != digest(reference_summary_name) or
            plan.get("reference_guard_source_sha256") != read(reference_plan)["guard_source_sha256"] or
            plan.get("layout_cache_by_seed") != reference_caches or len(reference_caches) != 12 or
            any(digest(value["relative_path"]) != value["sha256"] for value in reference_caches.values())):
        raise ValueError("Published warm replay must use all12 actual controlled reference layouts")
    clean = plan.get("clean_environment_audit", {})
    if not clean.get("path") or digest(clean["path"]) != clean.get("sha256"):
        raise ValueError("Published warm replay clean-environment provenance changed")
    progress = read((directory / "progress.json").as_posix())
    summary = read((directory / "summary.json").as_posix())
    rows, native_rows = summary.get("cases", []), summary.get("native_rows", [])
    if (progress.get("rows") != rows or progress.get("role") != warm.ROLE or summary.get("role") != warm.ROLE or
            [row.get("spec") for row in rows] != plan["cases"][:len(rows)] or len(rows) > 24 or
            progress.get("replay_plan_sha256") != expected_plan_sha256 or summary.get("replay_plan_sha256") != expected_plan_sha256 or
            progress.get("reference_protocol_sha256") != plan["reference_protocol_sha256"] or
            summary.get("reference_protocol_sha256") != plan["reference_protocol_sha256"]):
        raise ValueError("Published warm replay progress/summary/order/plan identities disagree")
    natives = {row["spec"]["label"]: row for row in native_rows}
    if len(natives) != len(native_rows):
        raise ValueError("Duplicate warm native result")
    if [native.get("spec") for native in native_rows] != [row["spec"] for row in rows if row["spec"]["label"] in natives]:
        raise ValueError("Published warm native records do not follow the observed outer execution order")
    for row in rows:
        spec, label = row["spec"], row["spec"]["label"]
        prefix = (directory / "outer" / label).as_posix()
        native_prefix = (directory / "cases" / label).as_posix()
        if read(prefix + ".outer.result.json") != row or not exists(prefix + ".wrapper.log"):
            raise ValueError("Published warm outer record or wrapper log changed")
        request = read(prefix + ".request.json")
        handshake = read(prefix + ".wrapper.handshake.json") if exists(prefix + ".wrapper.handshake.json") else {}
        completion = read(prefix + ".wrapper.complete.json") if exists(prefix + ".wrapper.complete.json") else {}
        monitor = row.get("outer_supervision", {})
        if (request.get("spec") != spec or request.get("plan_sha256") != expected_plan_sha256 or
                request.get("guard_sha256") != sources or request.get("reference_protocol_sha256") != plan["reference_protocol_sha256"]):
            raise ValueError("Published warm request differs from this exact plan/spec")
        binding = replay_guard.wrapper_binding_checks(handshake, completion, request, monitor.get("launcher_pid"),
            python_executable=handshake.get("python_executable"), python_prefix=handshake.get("python_prefix"))
        if row.get("wrapper_binding_checks") != binding:
            raise ValueError("Published warm wrapper ownership/token binding differs")
        for key, name in (("wrapper_handshake_sha256", prefix + ".wrapper.handshake.json"),
                          ("wrapper_completion_sha256", prefix + ".wrapper.complete.json")):
            if row.get(key) and digest(name) != row[key]:
                raise ValueError("Published warm wrapper metadata bytes changed")
        native = natives.get(label)
        file_identity = bool(native and exists(native_prefix + ".result.json") and
            read(native_prefix + ".result.json") == native and completion.get("native_result_sha256") == digest(native_prefix + ".result.json"))
        if native is not None:
            _recorded_native_bindings(plan["reference_protocol"], protocol, spec, native, warm.ROLE, read, digest, exists,
                case_directory=(directory / "cases").as_posix())
            if (row.get("native_result_sha256") != digest(native_prefix + ".result.json") or
                    row.get("native_result_relative_path") != "cases/" + label + ".result.json" or
                    row.get("native_passed") is not native.get("passed") or row.get("native_wall_s") != native.get("wall_s")):
                raise ValueError("Published warm native annotation differs from actual native bytes")
        before = read(native_prefix + ".started.json").get("layout_cache_before", {}) if exists(native_prefix + ".started.json") else {}
        after = (native or {}).get("initial_layout_cache", {})
        expected = reference_caches[str(spec["seed"])]
        input_valid = before.get("present") is True and before.get("sha256") == after.get("sha256") == expected["sha256"]
        if row.get("layout_before") != before or row.get("full_warm_input_binding_passed") is not input_valid:
            raise ValueError("Published full replay input was not the packaged warm reference")
        native_checks = replay_guard.native_supervision_checks(native, completion)
        elapsed = monitor.get("elapsed_s")
        strict = (isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and math.isfinite(elapsed) and
            0 <= elapsed <= 1800 and monitor.get("budget_s") == 1800 and monitor.get("exception") is None and monitor.get("outer_timed_out") is False)
        supervision = bool(file_identity and all(native_checks.values()) and not row.get("metadata_errors") and
            monitor.get("launcher_returncode") == 0 and all(binding.values()) and row.get("cleanup_confirmed") is True and
            row.get("source_and_guard_unchanged") is True)
        if (row.get("native_result_identity") is not file_identity or row.get("native_supervision_checks") != native_checks or
                monitor.get("strict_wall_passed") is not strict or row.get("strict_wall_passed") is not strict or
                row.get("supervision_passed") is not supervision or row.get("passed") is not (native is not None and native.get("passed") is True and strict and supervision)):
            raise ValueError("Published warm wall/source/native qualification cannot be forged")
    aggregate = validation.aggregate({**protocol, "role": warm.ROLE}, native_rows, {"passed": True}) if len(native_rows) == 24 else None
    actual_aggregate = {key: value for key, value in (summary.get("frozen_native_aggregate") or {}).items() if key != "created_at"}
    expected_aggregate = {key: value for key, value in (aggregate or {}).items() if key != "created_at"}
    if actual_aggregate != expected_aggregate:
        raise ValueError("Published warm frozen aggregate differs from preserved native rows")
    awake = summary.get("keep_awake", {})
    checks = warm.qualification_checks(plan, rows, aggregate, awake, True)
    counts = warm.summary_counts(rows, native_rows)
    reference_by_label = {row["spec"]["label"]: row for row in reference_summary["frozen_native_aggregate"]["cases"]}
    comparisons = []
    for native in native_rows:
        label = native["spec"]["label"]
        old = reference_by_label[label]
        comparisons.append({"label": label, "same_task_complete": native.get("task_complete") is old.get("task_complete"),
            "same_target_successes": (native.get("summary") or {}).get("successes") == (old.get("summary") or {}).get("successes"),
            "same_native_qualification": native.get("passed") is old.get("passed"),
            "same_recorded_decision_physics": bool(native.get("decision_physics_sha256")) and
                native.get("decision_physics_sha256") == old.get("decision_physics_sha256")})
    outcomes_match = len(comparisons) == 24 and all(row["same_task_complete"] and row["same_target_successes"] and row["same_native_qualification"] for row in comparisons)
    digests_match = len(comparisons) == 24 and all(row["same_recorded_decision_physics"] for row in comparisons)
    complete = len(rows) == 24
    if (summary.get("strict_checks") != checks or summary.get("candidate_controlled_qualification_passed") is not all(checks.values()) or
            summary.get("reproduction_acceptance_passed") is not (all(checks.values()) and outcomes_match) or
            summary.get("all24_native_passed") is not (len(native_rows) == 24 and all(row.get("passed") is True for row in native_rows)) or
            summary.get("passed") is not (all(checks.values()) and summary["all24_native_passed"]) or
            summary.get("completed_case_count") != len(rows) or summary.get("native_result_count") != len(native_rows) or
            any(summary.get(key) != value for key, value in counts.items()) or
            summary.get("reference_outcome_comparison") != comparisons or
            summary.get("reference_task_outcomes_all_match") is not outcomes_match or
            summary.get("recorded_decision_physics_all_match") is not digests_match or
            summary.get("complete") is not complete or progress.get("complete") is not complete or progress.get("keep_awake") != awake):
        raise ValueError("Published warm summary qualification/counts must recompute from all fixed24 cases")
    return {"complete": complete, "candidate_qualification_passed": all(checks.values()),
        "reproduction_acceptance_passed": all(checks.values()) and outcomes_match,
        "all24_native_passed": summary["all24_native_passed"], "all24_total_passed": summary["passed"],
        "plan_sha256": expected_plan_sha256, "recorded_case_count": len(rows), "native_result_count": len(native_rows),
        "checks": checks, "counts": counts, "reference_outcome_comparison": comparisons,
        "reference_task_outcomes_all_match": outcomes_match, "recorded_decision_physics_all_match": digests_match,
        "source_root_is_not_inferred_from_this_verifier": True,
        "full_warm_replay": True, "new_independent_layout_count": 0, "external_independent_reproduction_completed": False}


def _bindings(protocol_name, helper):
    return helper(protocol_name, lambda name: validation.read_json(archive_tools.checked_project_file(ROOT, name)),
        lambda name: validation.sha(archive_tools.checked_project_file(ROOT, name)), lambda name: (ROOT / name).is_file())


def _add_formal(collector, protocol_name, helper, label):
    caches, opaque = _bindings(protocol_name, helper)
    protocol = validation.read_json(ROOT / protocol_name)
    directory = PurePosixPath(protocol_name).parent
    for path in sorted((ROOT / directory).rglob("*")):
        if path.is_file():
            collector.add(path.relative_to(ROOT).as_posix(), reason=label + " complete registered outcomes, including failures")
    for name, value in protocol["source_sha256"].items():
        collector.add(name, value, label + " frozen complete source closure")
    collector.add(protocol["source_bundle"], protocol["source_bundle_sha256"], label + " source snapshot")
    for name, value in caches.items():
        collector.add(name, value, label + " actual paired input, including failed no-report cases")
    collector._parsed.update(opaque)
    return opaque


def collect(protocol_path, include_wheels=True):
    protocol_path = validation.project_path(protocol_path)
    identity = validation.verify(protocol_path)
    if not identity["passed"]:
        raise RuntimeError(identity)
    summary_path = protocol_path.parent / "summary.json"
    summary = validation.read_json(summary_path) if summary_path.is_file() else None
    progress = validation.read_json(protocol_path.parent / "progress.json")
    interrupted = None
    if summary is None or progress.get("complete") is not True:
        interrupted = interrupted_original_bindings(protocol_path.relative_to(ROOT).as_posix(), INTERRUPTION_LEDGER,
            lambda name: validation.read_json(ROOT / name), lambda name: validation.sha(ROOT / name),
            lambda name: (ROOT / name).is_file(),
            [path.relative_to(ROOT).as_posix() for path in protocol_path.parent.rglob("*") if path.is_file()])
    # Never use R4.collect here: its post-archive optional summary may refer to
    # its own ZIP, extracted package and later-edited postprocessing tools.
    stable = stable_publisher.collect(validation.parent.R3_PROTOCOL, include_wheels)
    collector = archive_tools.EvidenceCollector(ROOT)
    historical, opaque = set(stable["historical_provenance_json"]), set(stable["opaque_formal_invalid_reports"])
    for name, info in stable["files"].items():
        collector.add(name, info["sha256"], "stable R3/R2 dependencies and complete preserved evidence")
    collector._parsed.update(historical | opaque)
    opaque.update(_add_formal(collector, R4_PROTOCOL_NAME, preserved_R4_publisher.registered_evidence_bindings, "preserved R4"))
    relative = protocol_path.relative_to(ROOT).as_posix()
    if interrupted is None:
        opaque.update(_add_formal(collector, relative, registered_evidence_bindings, "R5"))
    else:
        ledger = validation.read_json(ROOT / INTERRUPTION_LEDGER)
        for name, value in ledger["original_artifact_graph"]["artifact_sha256"].items():
            collector.add(name, value, "unaltered typed interrupted R5 original evidence, including unknown terminal values")
        protocol = validation.read_json(protocol_path)
        for name, value in protocol["source_sha256"].items():
            collector.add(name, value, "interrupted original R5 frozen complete source closure")
        collector.add(protocol["source_bundle"], protocol["source_bundle_sha256"], "original R5 source snapshot")
        collector.add_bounded_directory(str(PurePosixPath(INTERRUPTION_LEDGER).parent), suffixes=(".json", ".log", ".txt"), maximum=128)
        for name, value in interrupted["cache_bindings"].items():
            collector.add(name, value, "actual interrupted-original initial input")
        opaque.update(interrupted["opaque_formal_invalid_reports"])
        collector._parsed.update(interrupted["opaque_formal_invalid_reports"])
    replay_plan = CONTROLLED_V2_PLAN if (ROOT / CONTROLLED_V2_PLAN).is_file() else f"{BASE}/controlled_replay_v1/replay_plan.json"
    controlled = {"status": "not_performed", "candidate_controlled_qualification_passed": False,
        "original_run_not_requalified": True, "new_independent_layout_count": 0}
    if (ROOT / replay_plan).is_file():
        controlled = controlled_replay_bindings(replay_plan, lambda name: validation.read_json(ROOT / name),
            lambda name: validation.sha(ROOT / name), lambda name: (ROOT / name).is_file(),
            version2=replay_plan == CONTROLLED_V2_PLAN,
            all_names=[path.relative_to(ROOT).as_posix() for path in protocol_path.parent.rglob("*") if path.is_file()])
        controlled["status"] = "completed" if controlled["complete"] else "stopped_incomplete"
        collector.add_bounded_directory(str(PurePosixPath(replay_plan).parent), suffixes=(".json", ".log"), maximum=1024)
        for name, value in controlled["layout_bindings"].items():
            collector.add(name, value, "controlled fixed24 recorded layout input; mixed cold/warm when schema2")
    for directory in ("output/research/ub4_r4/development", "output/research/ub4_r4/components",
        "output/research/ub4_r4_development/components", f"{BASE}/development", f"{BASE}/components",
        f"{BASE}/clean_runtime", "output/research/ub4_r5_development/components", f"{BASE}/runtime_budget"):
        if (ROOT / directory).is_dir():
            before = set(collector.entries)
            # Preserve repeated negative fixtures too. The R5 component tree
            # already exceeds 768 files; retain a finite explicit bound rather
            # than silently dropping earlier failures to fit the old limit.
            maximum = 2048 if directory.endswith("/components") else 768
            collector.add_bounded_directory(directory, suffixes=(".json", ".log", ".txt", ".prof"), maximum=maximum)
            old_json = {name for name in set(collector.entries) - before if name.endswith(".json")}
            historical.update(old_json)
            collector._parsed.update(old_json)
    optional = ("package_release_r4.py", "validate_r4_publication.py", "package_release_r5.py", "validate_r5_publication.py",
        "reproduce_published_package.py", "report_release_r4.py", "report_release_r5.py", "validate_release_launcher.py",
        "audit_runtime_budget_r5.py", "validate_runtime_budget_r5.py",
        "controlled_replay_r5.py", "validate_controlled_replay_r5.py", "probe_replay_supervision_r5.py",
        "controlled_validation_r5_v2.py", "validate_controlled_validation_r5_v2.py",
        "probe_controlled_validation_r5_v2.py", "validate_clean_smoke_timing_r5.py",
        "replay_published_fixed24_r5.py", "validate_published_fixed24_r5.py",
        "capture_interruption_r5.py", "validate_interruption_capture_r5.py",
        "validate_controlled_publication_r5_v2.py",
        "validate_delivery_warm_bindings_r5.py",
        "development_r4_recovery_ablation.py", "analyze_recovery_ablation.py", "analyze_navigation_failure.py", "analyze_navigation_repair.py",
        "REPRODUCIBILITY_UB4_R4.md", "external_reproduction_ub4_r4.md", "output/research/ub4_r4_completion_report.md",
        "REPRODUCIBILITY_UB4_R5.md", "external_reproduction_ub4_r5.md", "output/research/ub4_r5_completion_report.md",
        "output/research/ub4_r4/development/recovery_ablation_analysis.md",
        "output/research/ub4_r4/development/navigation_corner_diagnosis.md",
        "output/research/ub4_r4/report_correction_notice_v2.md",
        f"{BASE}/development/navigation_repair_analysis.md",
        f"{BASE}/bench_navigation_recovery_addendum.md",
        f"{BASE}/bench_navigation_recovery_protocol_template.json")
    for name in optional:
        if (ROOT / name).is_file():
            collector.add(name, reason="explicit postprocessing, documentation or byte-pinned historical narrative")
    collector.follow_hash_graph()
    preserved = validation.preserved_R4_identity()
    if not preserved["passed"]:
        raise ValueError("Preserved R4 complete formal graph changed during collection")
    formal_prefix = protocol_path.parent.relative_to(ROOT).as_posix() + "/"
    formal_graph = {name: info["sha256"] for name, info in sorted(collector.entries.items()) if name.startswith(formal_prefix)}
    return {"schema_version": 3, "release": "U-B4.9-R5", "validation_runner_source": RUNNER_SOURCE,
        "candidate_engine_alias": "r3", "baseline_engine_alias": "r2", "implementation_mapping": validation.IMPLEMENTATION_MAPPING,
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "qualification_protocol": relative, "qualification_protocol_sha256": identity["protocol_sha256"],
        "qualification_complete": interrupted is None, "qualification_passed": (summary or {}).get("passed"),
        "qualification_field_scope": "original_frozen_native_summary_only_not_effective_release_promotion",
        "independent_runtime_budget": runtime_budget_record(relative, lambda name: validation.read_json(ROOT / name)),
        "controlled_fixed24_replay": controlled,
        "original_interruption": interrupted,
        "qualification_formal_artifact_count": len(formal_graph),
        "qualification_formal_artifact_graph_sha256": hashlib.sha256(json.dumps(formal_graph, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "preserved_R3_protocol": R3_PROTOCOL_NAME, "preserved_R3_protocol_sha256": validation.parent.R3_PROTOCOL_SHA256,
        "preserved_R3_artifact_count": validation.parent.R3_ARTIFACT_COUNT,
        "preserved_R3_artifact_graph_sha256": validation.parent.R3_ARTIFACT_GRAPH_SHA256,
        "preserved_R4_protocol": R4_PROTOCOL_NAME, "preserved_R4_protocol_sha256": validation.R4_PROTOCOL_SHA256,
        "preserved_R4_artifact_count": validation.R4_ARTIFACT_COUNT, "preserved_R4_artifact_graph_sha256": validation.R4_ARTIFACT_GRAPH_SHA256,
        "R4_post_archive_summary_and_isolated_audit_not_recursively_included": True,
        "legacy_release_archives_embedded": False, "offline_windows_cp314_wheels_included": include_wheels,
        "installed_venv_included": False, "external_independent_reproduction": False, "hardware_validation_executed": False,
        "file_count": len(collector.entries), "payload_bytes": sum(info["bytes"] for info in collector.entries.values()),
        "files": {name: collector.entries[name] for name in sorted(collector.entries)},
        "historical_provenance_json": sorted(historical), "opaque_formal_invalid_reports": sorted(opaque),
        "historical_hash_policy": stable["historical_hash_policy"],
        "integrity_note": "Hashes identify content, not sender authenticity. All R3/R4/R5 registered failures remain included."}


def build(protocol_path, destination, include_wheels=True):
    manifest = collect(protocol_path, include_wheels)
    destination = validation.project_path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    archive_path = destination / "UB4_9_R5_reproduction.zip"
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with zipfile.ZipFile(archive_path, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, metadata in manifest["files"].items():
            source = archive_tools.checked_project_file(ROOT, name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, (stat.S_IFREG | 0o644) << 16
            digest, size = hashlib.sha256(), 0
            with source.open("rb") as handle, archive.open(info, "w", force_zip64=True) as stream:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
                    stream.write(chunk)
            if digest.hexdigest() != metadata["sha256"] or size != metadata["bytes"]:
                raise RuntimeError(f"File changed while packaging; incomplete archive retained: {name}")
        archive.writestr(archive_tools.INDEX_NAME, manifest_bytes)
    with (destination / archive_tools.INDEX_NAME).open("xb") as stream:
        stream.write(manifest_bytes)
    digest = validation.sha(archive_path)
    with archive_path.with_name(archive_path.name + ".sha256").open("x", encoding="ascii") as stream:
        stream.write(digest + "\n")
    return {"archive": str(archive_path), "archive_sha256": digest, "file_count": manifest["file_count"], "verification": verify_archive(archive_path)}


def verify_archive(archive_path):
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        members, folded, total = {}, set(), 0
        for info in archive.infolist():
            name = archive_tools.normalized_relative(info.filename)
            if name in members or name.casefold() in folded or info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Unsafe, ambiguous or directory archive entry")
            if info.file_size > archive_tools.MAX_SINGLE_FILE_BYTES:
                raise ValueError("Oversized archive member")
            if any(part.casefold() in {"venv", ".venv", "site-packages"} for part in PurePosixPath(name).parts):
                raise ValueError("Installed environments must not be reused from the archive")
            if PurePosixPath(name).name in {"UB4_9_R3_reproduction.zip", "UB4_9_R4_reproduction.zip"}:
                raise ValueError("Preserve old evidence directly, not nested old release ZIPs")
            if name.startswith("output/research/ub4_r4/isolated_package_acceptance") or name == "output/research/ub4_r4/clean_runtime_summary.json":
                raise ValueError("Post-archive R4 final audit/summary must not enter the R5 recursive evidence graph")
            members[name] = info
            folded.add(name.casefold())
            total += info.file_size
        if len(members) > archive_tools.MAX_FILES + 1 or total > archive_tools.MAX_TOTAL_BYTES:
            raise ValueError("Archive exceeds bounded inspection limits")
        index = members.get(archive_tools.INDEX_NAME)
        if index is None or index.file_size > archive_tools.MAX_JSON_BYTES:
            raise ValueError("Missing or oversized package index")
        manifest = json.loads(archive.read(index).decode("utf-8"), parse_constant=validation.engine.reject_constant)
        if (manifest.get("release") != "U-B4.9-R5" or manifest.get("validation_runner_source") != RUNNER_SOURCE or
                manifest.get("candidate_engine_alias") != "r3" or manifest.get("baseline_engine_alias") != "r2" or
                manifest.get("implementation_mapping") != validation.IMPLEMENTATION_MAPPING or
                manifest.get("installed_venv_included") is not False or manifest.get("legacy_release_archives_embedded") is not False or
                manifest.get("R4_post_archive_summary_and_isolated_audit_not_recursively_included") is not True):
            raise ValueError("Manifest misidentifies R5 aliases, runner or publication boundaries")
        expected = manifest["files"]
        if set(members) != set(expected) | {archive_tools.INDEX_NAME} or manifest["file_count"] != len(expected) or manifest["payload_bytes"] != sum(row["bytes"] for row in expected.values()):
            raise ValueError("Archive membership or bytes differ from the index")
        digests = {}
        for name, row in expected.items():
            digest = hashlib.sha256()
            with archive.open(members[name]) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if members[name].file_size != row["bytes"] or digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Archived file identity differs: {name}")
            digests[name] = digest.hexdigest()
        def read(name):
            name = archive_tools.normalized_relative(name)
            if members[name].file_size > archive_tools.MAX_JSON_BYTES:
                raise ValueError("Oversized JSON graph node")
            return json.loads(archive.read(members[name]).decode("utf-8-sig"), parse_constant=validation.engine.reject_constant)
        protocol_name = archive_tools.normalized_relative(manifest["qualification_protocol"])
        historical = set(manifest.get("historical_provenance_json", []))
        formal_prefixes = tuple(PurePosixPath(name).parent.as_posix() + "/" for name in (R3_PROTOCOL_NAME, R4_PROTOCOL_NAME, protocol_name))
        if not historical <= set(expected) or any(not name.endswith(".json") or not name.startswith(HISTORICAL_PREFIXES) or name.startswith(formal_prefixes) for name in historical):
            raise ValueError("A formal R3/R4/R5 record cannot be exempted as historical development provenance")
        opaque = set()
        for name, helper in ((R3_PROTOCOL_NAME, stable_publisher.registered_evidence_bindings),
            (R4_PROTOCOL_NAME, preserved_R4_publisher.registered_evidence_bindings)):
            _, failed_raw = helper(name, read, lambda key: digests[key], lambda key: key in members)
            opaque.update(failed_raw)
        interrupted = None
        if manifest.get("qualification_complete") is False:
            interrupted = interrupted_original_bindings(protocol_name, INTERRUPTION_LEDGER, read,
                lambda key: digests[key], lambda key: key in members, members)
            opaque.update(interrupted["opaque_formal_invalid_reports"])
        else:
            _, failed_raw = registered_evidence_bindings(protocol_name, read, lambda key: digests[key], lambda key: key in members)
            opaque.update(failed_raw)
        if manifest.get("original_interruption") != interrupted:
            raise ValueError("The typed original interruption cannot be omitted, fabricated or reclassified")
        if opaque != set(manifest.get("opaque_formal_invalid_reports", [])):
            raise ValueError("Opaque raw evidence must match actual failed formal parsing")
        for version, name, protocol_digest, count, graph_sha in (
            ("R3", R3_PROTOCOL_NAME, validation.parent.R3_PROTOCOL_SHA256, validation.parent.R3_ARTIFACT_COUNT, validation.parent.R3_ARTIFACT_GRAPH_SHA256),
            ("R4", R4_PROTOCOL_NAME, validation.R4_PROTOCOL_SHA256, validation.R4_ARTIFACT_COUNT, validation.R4_ARTIFACT_GRAPH_SHA256)):
            prefix = PurePosixPath(name).parent.as_posix() + "/"
            graph = {key: value for key, value in sorted(digests.items()) if key.startswith(prefix)}
            actual = hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if (manifest.get(f"preserved_{version}_protocol") != name or digests.get(name) != protocol_digest or
                    manifest.get(f"preserved_{version}_protocol_sha256") != protocol_digest or
                    len(graph) != count or actual != graph_sha or manifest.get(f"preserved_{version}_artifact_count") != count or
                    manifest.get(f"preserved_{version}_artifact_graph_sha256") != graph_sha):
                raise ValueError(f"Preserved {version} complete formal graph differs from the fixed original")
        edges = 0
        for name in members:
            if name == archive_tools.INDEX_NAME or not name.endswith(".json") or name in historical or name in opaque:
                continue
            for relative, digest, _ in archive_tools.declared_hashes(read(name)):
                if digests.get(relative) != digest:
                    raise ValueError(f"Frozen graph mismatch: {name} -> {relative}")
                edges += 1
            sidecar = PurePosixPath(name).with_suffix(".sha256").as_posix()
            if sidecar in members and archive.read(sidecar).decode("ascii").strip() != digests[name]:
                raise ValueError("Frozen JSON sidecar differs")
        protocol = read(protocol_name)
        summary = read((PurePosixPath(protocol_name).parent / "summary.json").as_posix()) if interrupted is None else None
        if (manifest.get("qualification_field_scope") != "original_frozen_native_summary_only_not_effective_release_promotion" or
            manifest.get("independent_runtime_budget") != runtime_budget_record(protocol_name, read)):
            raise ValueError("Independent runtime budget must match original unadjusted rows; native qualification cannot waive it")
        replay_plan = CONTROLLED_V2_PLAN if CONTROLLED_V2_PLAN in members else f"{BASE}/controlled_replay_v1/replay_plan.json"
        if replay_plan in members:
            controlled = controlled_replay_bindings(replay_plan, read, lambda name: digests[name], lambda name: name in members,
                version2=replay_plan == CONTROLLED_V2_PLAN, all_names=members)
            controlled["status"] = "completed" if controlled["complete"] else "stopped_incomplete"
        else:
            controlled = {"status": "not_performed", "candidate_controlled_qualification_passed": False,
                "original_run_not_requalified": True, "new_independent_layout_count": 0}
        if manifest.get("controlled_fixed24_replay") != controlled:
            raise ValueError("Controlled replay qualification must remain separate and fully bound to its own preserved cases")
        formal_prefix = PurePosixPath(protocol_name).parent.as_posix() + "/"
        formal_graph = {name: value for name, value in sorted(digests.items()) if name.startswith(formal_prefix)}
        formal_sha = hashlib.sha256(json.dumps(formal_graph, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if (digests.get(protocol_name) != manifest["qualification_protocol_sha256"] or
                digests.get(protocol["source_bundle"]) != protocol["source_bundle_sha256"] or
                manifest.get("qualification_complete") is not (interrupted is None) or
                manifest.get("qualification_passed") != (summary or {}).get("passed") or
                manifest.get("qualification_formal_artifact_count") != len(formal_graph) or
                manifest.get("qualification_formal_artifact_graph_sha256") != formal_sha):
            raise ValueError("The manifest must preserve the actual full R5 registered outcome")
        if controlled.get("status") != "not_performed" and (controlled.get("reference_original_formal_artifact_graph_sha256") != formal_sha or
            controlled.get("reference_original_formal_artifact_count") != len(formal_graph)):
            raise ValueError("Controlled replay must pin every original R5 formal artifact, not a subset")
        if manifest.get("offline_windows_cp314_wheels_included") is True:
            clean = "output/research/ub4_r3/clean_environment/"
            wheels = read(clean + "wheelhouse_manifest.json")["packages"]
            if len(wheels) != 21:
                raise ValueError("The exact 21 offline dependency wheels are required")
            for row in wheels.values():
                name = row["filename"]
                if PurePosixPath(name).name != name or "/" in name or "\\" in name or not name.endswith(".whl") or digests.get(clean + "wheelhouse/" + name) != row["sha256"]:
                    raise ValueError("Offline wheel filename or content differs from the provenance")
    digest = validation.sha(archive_path)
    sidecar = archive_path.with_name(archive_path.name + ".sha256")
    if sidecar.is_file() and sidecar.read_text(encoding="ascii").strip() != digest:
        raise ValueError("External archive digest differs")
    return {"passed": True, "release": "U-B4.9-R5", "file_count": len(expected), "declared_frozen_graph_edges_checked": edges,
        "passed_scope": "archive_integrity_not_method_promotion",
        "original_native_qualification_passed": manifest["qualification_passed"],
        "independent_runtime_budget": manifest["independent_runtime_budget"],
        "historical_json_records_byte_verified": len(historical), "archive_sha256": digest,
        "R3_and_R4_complete_formal_graphs_preserved": True, "extracted": False, "executed": False, "external_independent_reproduction": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--build", action="store_true")
    action.add_argument("--verify", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--without-wheels", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify_archive(args.verify)
    elif args.protocol is None:
        parser.error("--protocol is required for --plan/--build")
    elif args.build:
        if args.output_root is None:
            parser.error("--build requires a new --output-root")
        result = build(args.protocol, args.output_root, not args.without_wheels)
    else:
        manifest = collect(args.protocol, not args.without_wheels)
        result = {key: manifest[key] for key in ("release", "validation_runner_source", "qualification_complete", "qualification_passed", "file_count", "payload_bytes")}
        result["qualification_field_scope"] = manifest["qualification_field_scope"]
        result["independent_runtime_budget"] = manifest["independent_runtime_budget"]
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
