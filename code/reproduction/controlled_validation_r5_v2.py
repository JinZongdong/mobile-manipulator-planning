"""Fixed-protocol R5 validation after an externally interrupted partial batch.

The old native directory is immutable. This adapter privately reuses the
reviewed process/awake helpers; it does not create a terminal native result for
the interrupted worker or change any robot, physical gate, seed or retry.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import sys

ROOT = Path(__file__).resolve().parent
ROLE = "controlled_fixed24_mixed_cache_validation_after_interruption_not_new_dataset_not_external"
EXPECTED_PROTOCOL_SHA256 = "3937449561f62a46c6fd6e50011e3fc83b1b86713006bd6bbf05046447a4a17d"
OLD_SOURCES = {
    "controlled_replay_r5.py": "48f8904f9123250c51428008573a248ad8cec86a66dd2208d4810374eef3c3c3",
    "validate_controlled_replay_r5.py": "90a2594e75f6c999ce91e4b02f64aa12edc58d61239764bf3b5d5937162f0817",
}
GUARD_FILES = tuple(OLD_SOURCES) + ("controlled_validation_r5_v2.py", "validate_controlled_validation_r5_v2.py")
_spec = importlib.util.spec_from_file_location("_r5_interruption_private_process_helpers", ROOT / "controlled_replay_r5.py")
helpers = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = helpers
_spec.loader.exec_module(helpers)


def __getattr__(name):
    return getattr(helpers, name)


def source_hashes():
    hashes = {name: helpers.sha(ROOT / name) for name in GUARD_FILES}
    if any(hashes[name] != expected for name, expected in OLD_SOURCES.items()):
        raise RuntimeError("The reviewed old process helpers/test must remain byte-identical")
    return hashes


def partial_original_bindings(plan, read, digest, exists, formal_members=None):
    """Pure reader-based verification, also usable by the release publisher.

    No unknown terminal value is filled in. The source graph proves bytes and
    startup identity, not an unobserved worker exit or final physical state.
    """
    protocol_name = plan["reference_protocol"]
    directory = PurePosixPath(protocol_name).parent
    protocol = read(protocol_name)
    ledger = read(plan["original_interruption_ledger"])
    graph = plan["reference_original_artifact_sha256"]
    ledger_graph = ledger["original_artifact_graph"]
    progress = read((directory / "progress.json").as_posix())
    rows = progress.get("rows", [])
    specs = protocol.get("cases", [])
    checks = {
        "original_fixed_protocol": digest(protocol_name) == plan["reference_protocol_sha256"] == EXPECTED_PROTOCOL_SHA256,
        "fixed24_spec_and_order": len(specs) == 24 and specs == plan.get("cases"),
        "ledger_protocol_identity": ledger["original_protocol"].get("path") == protocol_name
            and ledger["original_protocol"].get("sha256") == EXPECTED_PROTOCOL_SHA256,
        "ledger_identity": digest(plan["original_interruption_ledger"]) == plan["original_interruption_ledger_sha256"],
        "partial_graph_exactly_bound_to_ledger": ledger_graph.get("artifact_sha256") == graph
            and ledger_graph.get("artifact_count") == len(graph) == plan["reference_original_formal_artifact_count"]
            and ledger_graph.get("artifact_graph_sha256") == helpers.object_sha(graph)
            == plan["reference_original_formal_artifact_graph_sha256"],
        "all_original_partial_bytes_preserved": bool(graph) and all(exists(name) and digest(name) == value for name, value in graph.items()),
        "original_is_incomplete_not_reclassified": progress.get("complete") is False
            and not exists((directory / "summary.json").as_posix()) and len(rows) == 11
            and [row.get("spec") for row in rows] == specs[:11],
        "ledger_does_not_claim_promotion_or_modify_original": ledger.get("qualification_or_promotion_claimed") is False
            and ledger.get("no_original_file_modified") is True
            and ledger.get("original_evidence_unchanged_during_capture") is True
            and ledger.get("original_progress_complete") is False
            and ledger.get("original_final_summary_present") is False,
    }
    observed = ledger.get("owned_process_observation") or {}
    checks["known_current_absence_of_all_four_old_processes"] = (
        observed.get("status") == "known" and observed.get("query_succeeded") is True
        and set(observed.get("queried_pids", [])) == {10132, 23272, 30684, 24716}
        and observed.get("observed_count") == 0 and observed.get("processes") == []
        and observed.get("read_only") is True and observed.get("no_process_terminated") is True)
    statuses = ledger.get("case_statuses")
    checks["ledger_all24_statuses_preserve_completed_interrupted_unstarted"] = (
        isinstance(statuses, list) and len(statuses) == 24
        and [item.get("spec") for item in statuses] == specs
        and [item.get("status") for item in statuses] == ["completed_native"] * 11
            + ["interrupted_without_final_native_result"] + ["not_started"] * 12)
    unknowns = (statuses[11].get("native_unknowns") if isinstance(statuses, list) and len(statuses) == 24 else None)
    unknown_names = {"native_exitcode", "native_returncode", "native_wall_s", "native_finished_at",
        "native_source_after", "native_source_unchanged", "final_state", "final_successes", "native_passed", "failure_cause"}
    checks["unknown_original_terminal_values_remain_null"] = isinstance(unknowns, dict) and set(unknowns) == unknown_names and all(
        value is None for value in unknowns.values())
    if formal_members is not None:
        checks["no_added_original_formal_files"] = set(formal_members) == set(graph)
    cache_by_seed = {}
    completed_bound = True
    for row in rows:
        case = row.get("spec", {})
        prefix = (directory / "cases" / case.get("label", "UNSAFE_MISSING_LABEL")).as_posix()
        start = read(prefix + ".started.json")
        completed_bound &= (read(prefix + ".result.json") == row
            and row.get("protocol_sha256") == EXPECTED_PROTOCOL_SHA256
            and digest(prefix + ".log") == row.get("log_sha256")
            and row.get("report_present") is True and digest(prefix + ".json") == row.get("report_sha256")
            and digest(prefix + ".handshake.json") == row.get("handshake_sha256")
            and read(prefix + ".handshake.json") == row.get("worker_handshake")
            and start.get("spec") == case and start.get("source_sha256") == protocol.get("source_sha256")
            and start.get("run_token") == row.get("run_token"))
        layout = row.get("initial_layout_cache") or {}
        seed = str(case.get("seed"))
        prior = cache_by_seed.setdefault(seed, layout.get("sha256"))
        completed_bound &= bool(layout.get("present") is True and layout.get("sha256")
            and prior == layout.get("sha256") and digest(layout["relative_path"]) == layout["sha256"])
    checks["eleven_native_records_remain_bound_not_reconstructed"] = bool(rows) and bool(completed_bound)
    opened = specs[11] if len(specs) == 24 else {}
    prefix = (directory / "cases" / opened.get("label", "UNSAFE_MISSING_LABEL")).as_posix()
    started = read(prefix + ".started.json")
    handshake = read(prefix + ".handshake.json")
    checks["opened_case_remains_without_final_native_result"] = (
        exists(prefix + ".started.json") and exists(prefix + ".handshake.json") and exists(prefix + ".log")
        and not exists(prefix + ".result.json") and not exists(prefix + ".json")
        and started.get("spec") == opened and started.get("source_sha256") == protocol.get("source_sha256")
        and handshake.get("run_token") == started.get("run_token")
        and handshake.get("binding", {}).get("label") == opened.get("label"))
    checks["later_twelve_cases_were_not_started_in_original"] = all(
        not exists((directory / "cases" / (case["label"] + suffix)).as_posix())
        for case in specs[12:] for suffix in (".json", ".result.json", ".started.json", ".handshake.json", ".log"))
    checks["original_wall_failure_is_not_waived"] = any(
        row.get("spec", {}).get("label") == "truth_assisted_02_r5"
        and row.get("wall_s") == 2131.1537177000428 and row.get("passed") is True for row in rows)
    return {"passed": all(checks.values()), "checks": checks,
        "completed_native_count": len(rows), "interrupted_opened_spec": opened,
        "never_started_specs": specs[12:], "original_cache_sha256_by_seed": cache_by_seed,
        "original_native_complete": False, "original_native_qualification_passed": None,
        "original_strict_wall_gate_observed_failure": checks["original_wall_failure_is_not_waived"],
        "unknown_native_terminal_values_inferred": False}


def _binding(plan):
    protocol_directory = helpers.project_path(plan["reference_protocol"]).parent
    members = [path.relative_to(ROOT).as_posix() for path in protocol_directory.rglob("*") if path.is_file()]
    return partial_original_bindings(plan,
        lambda name: helpers.read(helpers.project_path(name)),
        lambda name: helpers.sha(helpers.project_path(name)),
        lambda name: helpers.project_path(name).is_file(), members)


def layout_identity_checks(plan, original):
    layouts, specs = plan.get("initial_layout_inputs"), plan.get("cases", [])
    old = original.get("original_cache_sha256_by_seed", {})
    shape = isinstance(layouts, list) and len(layouts) == len(specs) == 24
    valid = shape and all(isinstance(layout, dict) and layout.get("label") == case.get("label")
        and layout.get("seed") == case.get("seed")
        and layout.get("expected_layout_cache_sha256") == old.get(str(case["seed"]))
        and layout.get("initial_cache_condition") == ("warm_preexisting_bound_to_original" if str(case["seed"]) in old else "cold_first_execution_not_prewarmed")
        for layout, case in zip(layouts or [], specs))
    return {"all24_layout_slots_in_original_order": bool(shape),
        "initial_warm_hashes_reconnect_to_original_and_cold_remains_unbound": bool(valid)}


def verify_plan(plan_path, runner):
    plan = helpers.read(plan_path)
    original = _binding(plan)
    checks = {"fixed_role_and_original_budget": plan.get("role") == ROLE
        and plan.get("expected_case_count") == 24 and plan.get("wall_budget_s_per_case") == 1800.
        and plan.get("native_timeout_s_per_case") == 1800.,
        "guard_sources": plan.get("guard_source_sha256") == source_hashes(),
        "original_partial_graph_and_ledger": original["passed"],
        "original_frozen_source_identity": runner.verify(helpers.project_path(plan["reference_protocol"])).get("passed") is True,
        "original_source_manifest_unchanged": plan.get("original_source_sha256") == helpers.read(
            helpers.project_path(plan["reference_protocol"])).get("source_sha256"),
        "all_preflight_input_pins": bool(plan.get("preflight_input_sha256")) and all(
            helpers.sha(helpers.project_path(name)) == digest for name, digest in plan.get("preflight_input_sha256", {}).items()),
        "user_power_statement_is_not_sensor_evidence": plan.get("power_condition", {}).get("user_attested") is True
            and plan.get("power_condition", {}).get("instrumented_AC_measurement") is False,
        **layout_identity_checks(plan, original)}
    return {"passed": all(checks.values()), "checks": checks, "original_partial": original}


def preflight_contract_checks(old_mock, new_mock, probe, audit, hashes, primary_probe_sha256, support_current_sha256):
    support = probe.get("probe_support_source_sha256")
    return {
        "reviewed_old64_mock_matches_unchanged_two_sources": old_mock.get("passed") is True
            and old_mock.get("guard_source_sha256") == OLD_SOURCES,
        "new_mock_matches_all_four_sources": new_mock.get("passed") is True
            and new_mock.get("guard_source_sha256") == hashes,
        "new_actual_probe_passes_on_this_adapter_and_primary_source": probe.get("passed") is True
            and probe.get("guard_source_sha256") == hashes
            and probe.get("probe_source_sha256") == primary_probe_sha256,
        "shared_actual_probe_support_is_explicit_and_unchanged": isinstance(support, dict)
            and set(support) == {"probe_replay_supervision_r5.py"} and support == support_current_sha256,
        "honest_original_interrupted_wall_failure_audit": audit.get("protocol_sha256") == EXPECTED_PROTOCOL_SHA256
            and audit.get("partial_snapshot") is True and audit.get("recorded_case_count") == 11
            and audit.get("strict_wall_gate_observed_failure") is True,
    }


def prepare(protocol_path, output_root, *, ledger, runtime_audit, old_mock_result,
            mock_result, probe_result, probe_source, ac_confirmed=False, runner=None):
    if ac_confirmed is not True:
        raise ValueError("User-attested AC/awake condition is required, not a hardware measurement")
    out, protocol_path = helpers.project_path(output_root), helpers.project_path(protocol_path)
    if out.exists() or out == protocol_path.parent or out.is_relative_to(protocol_path.parent):
        raise FileExistsError("Use a new directory, never modify the original partial batch")
    runner = runner or helpers.load_runner()
    protocol = helpers.read(protocol_path)
    graph = helpers.artifact_graph(protocol_path.parent)
    ledger = helpers.project_path(ledger)
    pins = {}
    for path in (ledger, runtime_audit, old_mock_result, mock_result, probe_result, probe_source):
        path = helpers.project_path(path)
        pins[helpers.relative(path)] = helpers.sha(path)
    plan = {"schema_version": 2, "role": ROLE, "prepared_at": helpers.now(), "executed": False,
        "reference_protocol": helpers.relative(protocol_path), "reference_protocol_sha256": helpers.sha(protocol_path),
        "reference_original_formal_artifact_graph_sha256": graph["artifact_graph_sha256"],
        "reference_original_formal_artifact_count": graph["artifact_count"], "reference_original_artifact_sha256": graph["artifact_sha256"],
        "original_interruption_ledger": helpers.relative(ledger), "original_interruption_ledger_sha256": helpers.sha(ledger),
        "original_native_complete": False, "original_native_summary_passed": None,
        "cases": deepcopy(protocol["cases"]), "expected_case_count": 24,
        "original_source_sha256": deepcopy(protocol["source_sha256"]), "guard_source_sha256": source_hashes(),
        "preflight_input_sha256": pins, "wall_budget_s_per_case": 1800., "native_timeout_s_per_case": protocol["timeout_s_per_case"],
        "poll_interval_s": helpers.POLL_S,
        "power_condition": {"user_attested": True, "recorded_at": helpers.now(), "instrumented_AC_measurement": False,
            "power_condition_source": "user confirmation in this conversation; not instrumented",
            "temporary_OS_request_flags": helpers.ES_CONTINUOUS | helpers.ES_SYSTEM_REQUIRED,
            "finally_clear_flags": helpers.ES_CONTINUOUS, "power_plan_or_display_settings_changed": False,
            "manual_sleep_prevented": False},
        "cache_condition": "mixed: original six seeds are warm; other six first executions generate cold inside the same 1800-second worker budget",
        "native_results_directory": "cases", "outer_results_directory": "outer",
        "qualification_definition": {"all24_total_pass": "all native tasks plus all original process/physical and outer wall/identity/cleanup/power gates pass",
            "candidate_controlled_qualification_pass": "all fixed24 supervised and within outer wall; original frozen R5 aggregate accepted; temporary request/clear and source identity valid",
            "baseline_task_failure_is_not_supervision_failure": True,
            "original_incomplete_or_over_budget_evidence_is_not_requalified": True},
        "interpretation_limits": ["Same fixed24 specs and 12 layouts, not a new dataset or additional independent N",
            "11 slots repeat completed native runs, one repeats an interrupted run, and 12 slots are first executions of already registered specs",
            "Original incomplete batch and its strict wall failure remain unchanged, not replaced or retroactively passed",
            "Cold first-layout generation stays inside the unchanged outer1800 budget; no prewarming or resampling",
            "Warm/cold process wall cannot be combined into a cold-start speed improvement claim",
            "No external independent reproduction or hardware validation is implied",
            "Temporary OS request is not resistance to user-requested sleep or a hard-real-time OS guarantee"]}
    original = _binding(plan)
    if not original["passed"] or not runner.verify(protocol_path).get("passed"):
        raise RuntimeError({"original_partial": original, "reason": "Original immutable evidence/source verification failed"})
    old_mock, new_mock, probe, audit = map(helpers.read, map(helpers.project_path,
        (old_mock_result, mock_result, probe_result, runtime_audit)))
    support = probe.get("probe_support_source_sha256")
    support_current = {"probe_replay_supervision_r5.py": helpers.sha(ROOT / "probe_replay_supervision_r5.py")}
    preflight = preflight_contract_checks(old_mock, new_mock, probe, audit, source_hashes(),
        helpers.sha(helpers.project_path(probe_source)), support_current)
    if not all(preflight.values()):
        raise RuntimeError({"preflight_checks": preflight})
    pins.update(support_current)
    plan.update(guard_mock_result=helpers.relative(mock_result), guard_mock_result_sha256=helpers.sha(mock_result),
        old_guard_mock_result=helpers.relative(old_mock_result), old_guard_mock_result_sha256=helpers.sha(old_mock_result),
        runtime_audit=helpers.relative(runtime_audit), runtime_audit_sha256=helpers.sha(runtime_audit),
        infrastructure_probe=helpers.relative(probe_result), infrastructure_probe_sha256=helpers.sha(probe_result),
        infrastructure_probe_source=helpers.relative(probe_source), infrastructure_probe_support_source_sha256=support)
    old_caches = original["original_cache_sha256_by_seed"]
    layouts = []
    for case in protocol["cases"]:
        seed = str(case["seed"])
        current = runner.engine.layout_input(case["seed"])
        expected = old_caches.get(seed)
        if ((expected and (current.get("present") is not True or current.get("sha256") != expected))
                or (not expected and current.get("present") is not False)):
            raise RuntimeError("Original warm cache changed, or an unseen layout was prewarmed")
        layouts.append({"label": case["label"], "seed": case["seed"], "expected_layout_cache_sha256": expected,
            "initial_cache_condition": "warm_preexisting_bound_to_original" if expected else "cold_first_execution_not_prewarmed",
            "layout_before_prepare": current})
    plan["initial_layout_inputs"] = layouts
    plan["initial_warm_seed_count"] = len(old_caches)
    plan["initial_cold_seed_count"] = len({case["seed"] for case in protocol["cases"]}) - len(old_caches)
    if plan["initial_warm_seed_count"] != 6 or plan["initial_cold_seed_count"] != 6:
        raise RuntimeError("The registered partial batch must retain its six-warm/six-cold partition")
    if not verify_plan_data(plan, runner)["passed"]:
        raise RuntimeError("Preparation final identity check failed")
    out.mkdir(parents=True, exist_ok=False)
    helpers.save(out / "replay_plan.json", plan)
    return plan


def verify_plan_data(plan, runner):
    original = _binding(plan)
    return {"passed": original["passed"] and all(layout_identity_checks(plan, original).values())
        and source_hashes() == plan["guard_source_sha256"]
        and all(helpers.sha(helpers.project_path(name)) == digest for name, digest in plan["preflight_input_sha256"].items())
        and runner.verify(helpers.project_path(plan["reference_protocol"])).get("passed") is True}


def check_layout_before(case, current, bound_by_seed):
    expected = bound_by_seed.get(str(case["seed"]))
    if expected is None:
        return current.get("present") is False and current.get("sha256") is None
    return current.get("present") is True and current.get("sha256") == expected


def bind_layout_after(case, current, native, bound_by_seed):
    layout = (native or {}).get("initial_layout_cache") or {}
    expected = bound_by_seed.get(str(case["seed"]))
    valid = (current.get("present") is True and bool(current.get("sha256"))
        and layout == current and (native or {}).get("checks", {}).get("initial_layout_input_identity") is True
        and (expected is None or expected == current.get("sha256")))
    if valid:
        bound_by_seed[str(case["seed"])] = current["sha256"]
    return bool(valid)


def controlled_qualification_checks(plan, rows, aggregate, keep_record, identity_passed, bound):
    """Recomputable gates; baseline task success is not a supervision gate."""
    return {"all_fixed24_completed_in_original_order": len(rows) == 24 and [row["spec"] for row in rows] == plan["cases"],
        "all_case_identity_cleanup_and_cache_passed": len(rows) == 24 and all(row.get("supervision_passed") is True for row in rows),
        "all_strict_outer_wall_cases_passed": len(rows) == 24 and all(row.get("strict_wall_passed") is True for row in rows),
        "temporary_OS_request_and_clear_acknowledged": keep_record.get("request_succeeded") is True
            and keep_record.get("clear_succeeded") is True and keep_record.get("same_thread_clear") is True,
        "original_frozen_aggregate_acceptance": aggregate is not None and aggregate.get("passed") is True,
        "original_partial_and_supervisor_identity_unchanged": identity_passed is True,
        "all_twelve_seed_inputs_bound_without_prewarming": len(bound) == 12 and len(rows) == 24
            and all(row.get("mixed_cache_input_binding_passed") is True for row in rows)}


def mixed_cache_summary(bound, rows):
    return {"initial_warm_seed_count": 6, "initial_cold_seed_count": 6,
        "bound_layout_cache_sha256_by_seed": deepcopy(bound),
        "cold_worker_count": sum(row.get("cache_execution_condition") == "cold_generation_in_worker_budget" for row in rows)}


def run(plan_path, runner=None):
    if os.name != "nt":
        raise RuntimeError("This supervisor uses Windows temporary execution-state requests")
    plan_path = helpers.project_path(plan_path)
    out, plan = plan_path.parent, helpers.read(plan_path)
    runner = runner or helpers.load_runner()
    if (out / "progress.json").exists() or (out / "summary.json").exists():
        raise FileExistsError("No overwrite or automatic resumption of an opened controlled batch")
    identity = verify_plan(plan_path, runner)
    if not identity["passed"]:
        raise RuntimeError(identity)
    progress = {"schema_version": 2, "role": ROLE, "reference_protocol_sha256": plan["reference_protocol_sha256"],
        "replay_plan_sha256": helpers.sha(plan_path), "expected_case_count": 24, "rows": [], "complete": False,
        "started_at": helpers.now(), "original_native_complete": False}
    helpers.save(out / "progress.json", progress)
    native_rows, bound = [], {}
    for layout in plan["initial_layout_inputs"]:
        if layout["expected_layout_cache_sha256"]:
            bound[str(layout["seed"])] = layout["expected_layout_cache_sha256"]
    original = identity["original_partial"]
    repeated_completed = {case["label"] for case in plan["cases"][:11]}
    interrupted_label = original["interrupted_opened_spec"]["label"]
    keep = helpers.TemporarySystemRequired()
    try:
        with keep:
            for case in plan["cases"]:
                if not verify_plan(plan_path, runner)["passed"]:
                    raise RuntimeError("Original/adapter/plan evidence changed; no further launch")
                before = runner.engine.layout_input(case["seed"])
                if not check_layout_before(case, before, bound):
                    raise RuntimeError("Mixed-cache condition changed; no regeneration, prewarming or launch")
                print(json.dumps({"starting": case["label"], "role": ROLE, "cache_before_present": before.get("present")}), flush=True)
                row, native = helpers.run_outer_case(case, out, plan_path, plan, runner)
                after = runner.engine.layout_input(case["seed"])
                before_matches_native_start = row.get("layout_before") == before
                cache_bound = before_matches_native_start and bind_layout_after(case, after, native, bound)
                row.update(layout_before=before, layout_after=after, mixed_cache_input_binding_passed=cache_bound,
                    prelaunch_cache_matches_native_start=before_matches_native_start,
                    bound_layout_cache_sha256=bound.get(str(case["seed"])),
                    cache_execution_condition="warm_restore" if before.get("present") else "cold_generation_in_worker_budget",
                    execution_exposure_kind="repeat_completed_native" if case["label"] in repeated_completed
                        else "repeat_interrupted_native" if case["label"] == interrupted_label else "first_native_execution_of_fixed_protocol_case")
                row["supervision_passed"] &= cache_bound
                row["passed"] &= cache_bound
                helpers.save(out / "outer" / (case["label"] + ".outer.result.json"), row, exclusive=False)
                progress["rows"].append(row)
                if native is not None:
                    native_rows.append(native)
                progress["bound_layout_cache_sha256_by_seed"] = deepcopy(bound)
                helpers.save(out / "progress.json", progress, exclusive=False)
                print(json.dumps({"case": case["label"], "native_passed": row["native_passed"],
                    "strict_wall_passed": row["strict_wall_passed"], "outer_elapsed_s": row["outer_supervision"]["elapsed_s"]}), flush=True)
                if (row["cleanup_unconfirmed"] or not row["supervision_passed"] or row.get("wrapper_exception")
                        or row["outer_supervision"].get("exception")):
                    progress.update(stopped_case=case["label"], stop_reason="cleanup_identity_cache_or_interruption_requires_review")
                    break
    except BaseException as exc:
        progress["exception"] = {"type": type(exc).__name__, "message": str(exc)}
    progress.update(keep_awake=deepcopy(keep.record), complete=len(progress["rows"]) == 24,
        finished_at=helpers.now(), bound_layout_cache_sha256_by_seed=deepcopy(bound))
    helpers.save(out / "progress.json", progress, exclusive=False)
    aggregate = None
    if len(native_rows) == 24 and [row.get("spec") for row in native_rows] == plan["cases"]:
        aggregate = runner.aggregate({**helpers.read(helpers.project_path(plan["reference_protocol"])), "role": ROLE},
            native_rows, runner.verify(helpers.project_path(plan["reference_protocol"])))
    rows = progress["rows"]
    checks = controlled_qualification_checks(plan, rows, aggregate, keep.record,
        verify_plan(plan_path, runner)["passed"], bound)
    all_native = len(native_rows) == 24 and all(row.get("passed") is True for row in native_rows)
    summary = {"schema_version": 2, "role": ROLE, "created_at": helpers.now(),
        "reference_protocol_sha256": plan["reference_protocol_sha256"],
        "reference_original_formal_artifact_graph_sha256": plan["reference_original_formal_artifact_graph_sha256"],
        "reference_original_formal_artifact_count": plan["reference_original_formal_artifact_count"],
        "replay_plan_sha256": helpers.sha(plan_path), "expected_case_count": 24, "completed_case_count": len(rows),
        "native_result_count": len(native_rows), "native_passed_count": sum(row.get("passed") is True for row in native_rows),
        "strict_wall_passed_count": sum(row.get("strict_wall_passed") is True for row in rows),
        "supervision_passed_count": sum(row.get("supervision_passed") is True for row in rows),
        "strict_case_passed_count": sum(row.get("passed") is True for row in rows),
        "candidate_controlled_qualification_checks": checks, "candidate_controlled_qualification_passed": all(checks.values()),
        "checks": {**checks, "all_native_cases_passed": all_native}, "passed": all(checks.values()) and all_native,
        "keep_awake": deepcopy(keep.record), "cases": rows, "frozen_native_aggregate": aggregate,
        "mixed_cache_binding": mixed_cache_summary(bound, rows),
        "original_native_complete": False, "original_native_qualification_passed": None,
        "original_strict_wall_gate_observed_failure": True,
        "interpretation_limits": plan["interpretation_limits"], "external_independent_reproduction_completed": False}
    helpers.save(out / "summary.json", summary)
    return summary


# Only this private helper module is parameterized; the imported legacy module
# and all four source files retain their original bytes and behavior elsewhere.
helpers.ROLE = ROLE
helpers.__file__ = str(Path(__file__).resolve())
helpers.source_hashes = source_hashes
helpers.verify_plan = verify_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for name in ("protocol", "output-root", "ledger", "runtime-audit", "old-mock-result", "mock-result", "probe-result", "probe-source"):
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument("--ac-confirmed", action="store_true")
    execute = sub.add_parser("run"); execute.add_argument("--plan", type=Path, required=True)
    worker = sub.add_parser("_case"); worker.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        values = vars(args).copy(); values.pop("command")
        values["protocol_path"] = values.pop("protocol")
        result = prepare(**values)
        print(json.dumps({"prepared": True, "executed": False, "expected_case_count": result["expected_case_count"]}))
    elif args.command == "_case":
        result = helpers.wrapper_case(helpers.project_path(args.request))
        if result.get("exception") or result.get("cleanup_confirmed") is not True:
            raise SystemExit(2)
    else:
        result = run(args.plan)
        print(json.dumps({key: result[key] for key in ("passed", "candidate_controlled_qualification_passed", "completed_case_count", "native_passed_count", "strict_wall_passed_count")}))
        if not result["candidate_controlled_qualification_passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
