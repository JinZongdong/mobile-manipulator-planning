"""In-memory interruption/mixed-cache contracts; no robot or power request."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import controlled_validation_r5_v2 as adapter

g = adapter.helpers


def fixture():
    protocol_name = "output/research/ub4_r5/paired_holdout/protocol.json"
    ledger_name = "output/research/ub4_r5/interruption_recovery/original_interruption_ledger_v1.json"
    protocol, ledger = g.read(adapter.ROOT / protocol_name), g.read(adapter.ROOT / ledger_name)
    graph = ledger["original_artifact_graph"]
    hashes = {**graph["artifact_sha256"], ledger_name: g.sha(adapter.ROOT / ledger_name)}
    documents = {protocol_name: protocol, ledger_name: ledger}
    progress_name = "output/research/ub4_r5/paired_holdout/progress.json"
    progress = g.read(adapter.ROOT / progress_name)
    documents[progress_name] = progress
    for name in graph["artifact_sha256"]:
        if name.endswith((".result.json", ".started.json", ".handshake.json")):
            documents[name] = g.read(adapter.ROOT / name)
    for row in progress["rows"]:
        layout = row["initial_layout_cache"]
        hashes[layout["relative_path"]] = layout["sha256"]
    plan = {"reference_protocol": protocol_name, "reference_protocol_sha256": adapter.EXPECTED_PROTOCOL_SHA256,
        "original_interruption_ledger": ledger_name, "original_interruption_ledger_sha256": hashes[ledger_name],
        "reference_original_formal_artifact_count": graph["artifact_count"],
        "reference_original_formal_artifact_graph_sha256": graph["artifact_graph_sha256"],
        "reference_original_artifact_sha256": deepcopy(graph["artifact_sha256"]), "cases": deepcopy(protocol["cases"])}
    return plan, documents, hashes


def bind(plan, docs, hashes, members=None):
    return adapter.partial_original_bindings(plan, lambda name: deepcopy(docs[name]),
        lambda name: hashes[name], lambda name: name in hashes,
        members if members is not None else list(plan["reference_original_artifact_sha256"]))


def simulated_run(plan, original, *, baseline_failure=False, corrupt_before=False,
                  corrupt_after=False, prewarm=False, change_second=False, fail_clear=False,
                  interrupt_after=None, source_failure_after=None, wall_failure=False, cleanup_unknown=False):
    specs = plan["cases"]
    warmed = original["original_cache_sha256_by_seed"]
    states = {key: {"present": True, "sha256": value, "cache_identity_valid": True} for key, value in warmed.items()}
    inputs = [{"label": case["label"], "seed": case["seed"], "expected_layout_cache_sha256": warmed.get(str(case["seed"])),
        "initial_cache_condition": "warm_preexisting_bound_to_original" if str(case["seed"]) in warmed else "cold_first_execution_not_prewarmed"}
        for case in specs]
    plan = {**deepcopy(plan), "initial_layout_inputs": inputs, "interpretation_limits": ["SYNTHETIC"],
        "role": adapter.ROLE, "guard_source_sha256": {"SYNTHETIC": "not a physical run"}}
    out = adapter.ROOT / "output/research/ub4_r5/components/SYNTHETIC_V2_NOFILE_RUN"
    plan_path = out / "replay_plan.json"
    written, launched, native_pairs = {}, [], []
    class Keep:
        def __init__(self): self.record = {"request_succeeded": True, "clear_succeeded": not fail_clear, "same_thread_clear": True}
        def __enter__(self): return self
        def __exit__(self, *exc): return False
    def layout(seed):
        return deepcopy(states.get(str(seed), {"present": False}))
    def outer(case, *args):
        if interrupt_after is not None and len(launched) == interrupt_after:
            raise KeyboardInterrupt("SYNTHETIC interruption")
        before = layout(case["seed"])
        seed = str(case["seed"])
        states.setdefault(seed, {"present": True, "sha256": "SYNTHETIC-" + seed, "cache_identity_valid": True})
        native = {"spec": deepcopy(case), "passed": not (baseline_failure and case["implementation"] == "r2"),
            "initial_layout_cache": layout(case["seed"]), "checks": {"initial_layout_input_identity": not corrupt_after}}
        row = {"spec": deepcopy(case), "native_passed": native["passed"], "strict_wall_passed": not wall_failure,
            "supervision_passed": not cleanup_unknown, "passed": native["passed"] and not wall_failure and not cleanup_unknown,
            "cleanup_unconfirmed": cleanup_unknown,
            "outer_supervision": {"elapsed_s": 1., "exception": None}, "wrapper_exception": None,
            "layout_before": {"present": "SYNTHETIC_MISMATCH"} if corrupt_before else before}
        launched.append(case["label"])
        native_pairs.append((native, deepcopy(native)))
        if change_second and len(launched) == 1:
            states[seed]["sha256"] = "SYNTHETIC_CHANGED_BETWEEN_PAIR"
        return row, native
    calls = [0]
    def verify(*args):
        calls[0] += 1
        valid = source_failure_after is None or len(launched) < source_failure_after
        return {"passed": valid, "original_partial": original}
    if prewarm:
        seed = next(str(case["seed"]) for case in specs if str(case["seed"]) not in warmed)
        states[seed] = {"present": True, "sha256": "UNAUTHORIZED_PREWARM", "cache_identity_valid": True}
    runner = SimpleNamespace(engine=SimpleNamespace(layout_input=layout), verify=lambda *args: {"passed": True},
        aggregate=lambda *args: {"passed": True})
    def read(path):
        return deepcopy(plan if Path(path) == plan_path else {"cases": specs, "role": "SYNTHETIC_PROTOCOL"})
    with patch.object(adapter, "verify_plan", side_effect=verify), patch.object(g, "read", side_effect=read), \
         patch.object(g, "sha", return_value="SYNTHETIC_DIGEST"), patch.object(g, "save", side_effect=lambda path, value, **kw: written.__setitem__(str(path), deepcopy(value))), \
         patch.object(g, "TemporarySystemRequired", Keep), patch.object(g, "run_outer_case", side_effect=outer), \
         patch("builtins.print"):
        summary = adapter.run(plan_path, runner)
    written["SYNTHETIC_NATIVE_ROWS_UNCHANGED"] = all(row == before for row, before in native_pairs)
    return summary, launched, written


def run():
    checks = {}
    base_plan, base_docs, base_hashes = fixture()
    original = bind(base_plan, base_docs, base_hashes)
    checks["actual_immutable_partial_fixture_has_eleven_native_one_interrupted_twelve_unstarted"] = (
        original["passed"] and original["completed_native_count"] == 11 and len(original["never_started_specs"]) == 12
        and len(original["original_cache_sha256_by_seed"]) == 6)
    checks["no_fake_native_end_was_inferred"] = original["unknown_native_terminal_values_inferred"] is False
    checks["old_over_budget_native_pass_stays_failure_context"] = original["original_strict_wall_gate_observed_failure"] is True
    ledger_name, protocol_name = base_plan["original_interruption_ledger"], base_plan["reference_protocol"]
    progress_name = "output/research/ub4_r5/paired_holdout/progress.json"
    def mutation(label, mutate, failed_key):
        plan, docs, hashes = deepcopy(base_plan), deepcopy(base_docs), dict(base_hashes)
        mutate(plan, docs, hashes)
        result = bind(plan, docs, hashes)
        checks[label] = result["passed"] is False and result["checks"].get(failed_key) is False
    mutation("original_progress_cannot_be_relabelled_complete", lambda p,d,h: d[progress_name].update(complete=True), "original_is_incomplete_not_reclassified")
    mutation("original_row_cannot_be_silently_dropped", lambda p,d,h: d[progress_name]["rows"].pop(), "original_is_incomplete_not_reclassified")
    mutation("original_protocol_spec_order_cannot_change", lambda p,d,h: p["cases"].reverse(), "fixed24_spec_and_order")
    mutation("original_graph_cannot_omit_a_file", lambda p,d,h: p["reference_original_artifact_sha256"].pop(next(iter(p["reference_original_artifact_sha256"]))), "partial_graph_exactly_bound_to_ledger")
    mutation("original_bytes_cannot_change", lambda p,d,h: h.update({next(iter(p["reference_original_artifact_sha256"])): "SYNTHETIC_CHANGED"}), "all_original_partial_bytes_preserved")
    mutation("ledger_cannot_claim_promotion", lambda p,d,h: d[ledger_name].update(qualification_or_promotion_claimed=True), "ledger_does_not_claim_promotion_or_modify_original")
    mutation("unknown_PID_query_cannot_mean_zero_processes", lambda p,d,h: d[ledger_name]["owned_process_observation"].update(status="unknown"), "known_current_absence_of_all_four_old_processes")
    mutation("a_live_old_process_blocks_continuation", lambda p,d,h: d[ledger_name]["owned_process_observation"].update(observed_count=1,processes=[{"pid":23272}]), "known_current_absence_of_all_four_old_processes")
    mutation("missing_PID_scope_is_not_confirmation", lambda p,d,h: d[ledger_name]["owned_process_observation"]["queried_pids"].pop(), "known_current_absence_of_all_four_old_processes")
    mutation("interrupted_case_cannot_be_called_completed", lambda p,d,h: d[ledger_name]["case_statuses"][11].update(status="completed_native"), "ledger_all24_statuses_preserve_completed_interrupted_unstarted")
    mutation("interrupted_returncode_cannot_be_guessed", lambda p,d,h: d[ledger_name]["case_statuses"][11]["native_unknowns"].update(native_returncode=-9), "unknown_original_terminal_values_remain_null")
    mutation("interrupted_wall_cannot_be_inferred_from_clock_or_mtime", lambda p,d,h: d[ledger_name]["case_statuses"][11]["native_unknowns"].update(native_wall_s=123), "unknown_original_terminal_values_remain_null")
    mutation("missing_unknown_fields_are_not_a_complete_typed_record", lambda p,d,h: d[ledger_name]["case_statuses"][11]["native_unknowns"].pop("native_passed"), "unknown_original_terminal_values_remain_null")
    mutation("native_strict_wall_failure_cannot_be_erased", lambda p,d,h: next(row for row in d[progress_name]["rows"] if row["spec"]["label"]=="truth_assisted_02_r5").update(wall_s=1700), "original_wall_failure_is_not_waived")
    pending_prefix = "output/research/ub4_r5/paired_holdout/cases/" + base_plan["cases"][11]["label"]
    mutation("fake_terminal_native_result_is_rejected", lambda p,d,h: h.update({pending_prefix+".result.json":"SYNTHETIC"}), "opened_case_remains_without_final_native_result")
    next_prefix = "output/research/ub4_r5/paired_holdout/cases/" + base_plan["cases"][12]["label"]
    mutation("later_original_case_cannot_be_secretly_started", lambda p,d,h: h.update({next_prefix+".started.json":"SYNTHETIC"}), "later_twelve_cases_were_not_started_in_original")
    members = list(base_plan["reference_original_artifact_sha256"]) + ["output/research/ub4_r5/paired_holdout/ADDED.json"]
    checks["extra_original_formal_file_is_not_ignored"] = not bind(base_plan, base_docs, base_hashes, members)["checks"]["no_added_original_formal_files"]
    warmed = original["original_cache_sha256_by_seed"]
    layouts = [{"label": case["label"], "seed": case["seed"], "expected_layout_cache_sha256": warmed.get(str(case["seed"])),
        "initial_cache_condition": "warm_preexisting_bound_to_original" if str(case["seed"]) in warmed else "cold_first_execution_not_prewarmed"}
        for case in base_plan["cases"]]
    layout_plan = {**deepcopy(base_plan), "initial_layout_inputs": layouts}
    checks["six_warm_six_cold_original_layout_plan_is_valid"] = all(adapter.layout_identity_checks(layout_plan, original).values())
    short = deepcopy(layout_plan); short["initial_layout_inputs"].pop()
    checks["short_layout_table_cannot_skip_fixed_specs"] = not all(adapter.layout_identity_checks(short, original).values())
    reordered = deepcopy(layout_plan); reordered["initial_layout_inputs"].reverse()
    checks["layout_table_reorder_is_rejected"] = not all(adapter.layout_identity_checks(reordered, original).values())
    forged = deepcopy(layout_plan); forged["initial_layout_inputs"][0]["expected_layout_cache_sha256"] = "BAD"
    checks["warm_SHA_cannot_detach_from_old_native_record"] = not all(adapter.layout_identity_checks(forged, original).values())
    case = base_plan["cases"][12]
    checks["first_cold_seed_must_really_be_missing"] = adapter.check_layout_before(case, {"present":False}, {})
    checks["prewarming_before_first_cold_worker_is_rejected"] = not adapter.check_layout_before(case, {"present":True,"sha256":"BAD"}, {})
    after = {"present":True,"sha256":"SYNTHETIC_GENERATED","cache_identity_valid":True}
    native = {"initial_layout_cache":deepcopy(after),"checks":{"initial_layout_input_identity":True}}
    registry = {}
    checks["first_cold_generated_input_becomes_exact_pair_SHA"] = adapter.bind_layout_after(case, after, native, registry) and registry[str(case["seed"])]==after["sha256"]
    checks["second_pair_must_restore_the_first_generated_SHA"] = adapter.check_layout_before(case, after, registry)
    checks["second_pair_different_SHA_is_rejected"] = not adapter.check_layout_before(case,{**after,"sha256":"CHANGED"},registry)
    bad_native = deepcopy(native); bad_native["checks"]["initial_layout_input_identity"]=False
    checks["generated_cache_without_native_input_identity_is_not_bound"] = not adapter.bind_layout_after(case, after, bad_native, {})
    bad_native = deepcopy(native); bad_native["initial_layout_cache"]["sha256"]="OTHER"
    checks["native_and_actual_generated_cache_mismatch_is_rejected"] = not adapter.bind_layout_after(case, after, bad_native, {})
    hashes = adapter.source_hashes()
    preflight_fixture = {
        "old": {"passed":True,"guard_source_sha256":deepcopy(adapter.OLD_SOURCES)},
        "new": {"passed":True,"guard_source_sha256":hashes},
        "probe": {"passed":True,"guard_source_sha256":hashes,"probe_source_sha256":"SYNTHETIC_PRIMARY",
            "probe_support_source_sha256":{"probe_replay_supervision_r5.py":"SYNTHETIC_SUPPORT"}},
        "audit": {"protocol_sha256":adapter.EXPECTED_PROTOCOL_SHA256,"partial_snapshot":True,
            "recorded_case_count":11,"strict_wall_gate_observed_failure":True}}
    def preflight(values):
        return adapter.preflight_contract_checks(values["old"],values["new"],values["probe"],values["audit"],
            hashes,"SYNTHETIC_PRIMARY",{"probe_replay_supervision_r5.py":"SYNTHETIC_SUPPORT"})
    checks["fully_pinned_preflight_evidence_contract_is_accepted"] = all(preflight(preflight_fixture).values())
    for label, group, update, target in (
        ("old64_failure", "old", {"passed":False}, "reviewed_old64_mock_matches_unchanged_two_sources"),
        ("old64_other_source", "old", {"guard_source_sha256":{}}, "reviewed_old64_mock_matches_unchanged_two_sources"),
        ("new_mock_failure", "new", {"passed":False}, "new_mock_matches_all_four_sources"),
        ("new_mock_other_source", "new", {"guard_source_sha256":{}}, "new_mock_matches_all_four_sources"),
        ("failed_or_AC_unknown_actual_probe", "probe", {"passed":False}, "new_actual_probe_passes_on_this_adapter_and_primary_source"),
        ("actual_probe_other_guard", "probe", {"guard_source_sha256":{}}, "new_actual_probe_passes_on_this_adapter_and_primary_source"),
        ("actual_probe_other_primary", "probe", {"probe_source_sha256":"OTHER"}, "new_actual_probe_passes_on_this_adapter_and_primary_source"),
        ("empty_probe_support_map", "probe", {"probe_support_source_sha256":{}}, "shared_actual_probe_support_is_explicit_and_unchanged"),
        ("missing_probe_support_map", "probe", {"probe_support_source_sha256":None}, "shared_actual_probe_support_is_explicit_and_unchanged"),
        ("hidden_extra_probe_support", "probe", {"probe_support_source_sha256":{"probe_replay_supervision_r5.py":"SYNTHETIC_SUPPORT","HIDDEN.py":"BAD"}}, "shared_actual_probe_support_is_explicit_and_unchanged"),
        ("changed_shared_probe_source", "probe", {"probe_support_source_sha256":{"probe_replay_supervision_r5.py":"OTHER"}}, "shared_actual_probe_support_is_explicit_and_unchanged"),
        ("audit_fabricated_complete", "audit", {"partial_snapshot":False}, "honest_original_interrupted_wall_failure_audit"),
        ("audit_other_case_count", "audit", {"recorded_case_count":24}, "honest_original_interrupted_wall_failure_audit"),
        ("audit_erases_wall_failure", "audit", {"strict_wall_gate_observed_failure":False}, "honest_original_interrupted_wall_failure_audit"),
        ("audit_other_protocol", "audit", {"protocol_sha256":"OTHER"}, "honest_original_interrupted_wall_failure_audit")):
        invalid=deepcopy(preflight_fixture);invalid[group].update(update)
        checks[label+"_refuses_preparation"] = preflight(invalid)[target] is False
    summary, launched, written = simulated_run(base_plan, original)
    checks["all_fixed24_specs_and_order_execute_without_new_seeds"] = launched == [case["label"] for case in base_plan["cases"]]
    checks["successful_controlled_candidate_and_all24_observations_pass"] = summary["passed"] is True and summary["candidate_controlled_qualification_passed"] is True
    checks["exactly_six_cold_workers_generate_and_eighteen_restore"] = summary["mixed_cache_binding"]["cold_worker_count"] == 6 and len(summary["mixed_cache_binding"]["bound_layout_cache_sha256_by_seed"]) == 12
    exposures = [row["execution_exposure_kind"] for row in summary["cases"]]
    checks["eleven_repeated_one_interrupted_twelve_first_executions_are_explicit"] = exposures == ["repeat_completed_native"]*11+["repeat_interrupted_native"]+["first_native_execution_of_fixed_protocol_case"]*12
    checks["old_incomplete_and_wall_failure_are_not_requalified"] = summary["original_native_complete"] is False and summary["original_native_qualification_passed"] is None and summary["original_strict_wall_gate_observed_failure"] is True
    checks["native_rows_and_outer_cache_metadata_stay_separate"] = written["SYNTHETIC_NATIVE_ROWS_UNCHANGED"] and all("mixed_cache_input_binding_passed" in row for row in summary["cases"])
    checks["mock_supervisor_never_writes_original_formal_directory"] = all(
        "paired_holdout" not in path for path in written if path != "SYNTHETIC_NATIVE_ROWS_UNCHANGED")
    failed_baseline, labels, _ = simulated_run(base_plan, original, baseline_failure=True)
    checks["baseline_normal_task_failure_is_not_a_supervision_failure"] = len(labels)==24 and failed_baseline["candidate_controlled_qualification_passed"] is True and failed_baseline["passed"] is False
    for label, options in (("native_start_cache_race", {"corrupt_before":True}), ("native_input_identity", {"corrupt_after":True}),
                           ("unauthorized_prewarm", {"prewarm":True}), ("cache_changed_between_pair", {"change_second":True}),
                           ("source_drift", {"source_failure_after":2}), ("interruption", {"interrupt_after":2}),
                           ("cleanup_unknown", {"cleanup_unknown":True})):
        failed, labels, _ = simulated_run(base_plan, original, **options)
        checks[label+"_stops_later_launch_and_retains_full_denominator"] = len(labels)<24 and failed["candidate_controlled_qualification_passed"] is False and failed["expected_case_count"]==24
    clear_failed, labels, _ = simulated_run(base_plan, original, fail_clear=True)
    checks["power_clear_failure_cannot_qualify_completed_tasks"] = len(labels)==24 and clear_failed["candidate_controlled_qualification_passed"] is False
    wall_failed, labels, _ = simulated_run(base_plan, original, wall_failure=True)
    checks["normal_native_completion_cannot_waive_external_wall_failure"] = len(labels)==24 and wall_failed["candidate_controlled_qualification_passed"] is False
    checks["old_helpers_source_files_are_exact_and_pinned"] = {name:g.sha(adapter.ROOT/name) for name in adapter.OLD_SOURCES} == adapter.OLD_SOURCES
    import controlled_replay_r5 as unmodified
    checks["private_adapter_does_not_mutate_original_imported_guard"] = unmodified.ROLE != adapter.ROLE and unmodified.__file__ != adapter.helpers.__file__
    checks["no_robot_or_simulator_imported_by_mock_suite"] = not any(name.startswith("main_ub4") or name=="sim" for name in __import__("sys").modules)
    return {"schema_version":1,"scope":"in-memory mutation and fake-process tests using immutable registered evidence as fixture; no robot, new seed, power request or original edit",
        "passed":all(checks.values()),"checks":checks,"guard_source_sha256":adapter.source_hashes()}


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); result=run(); g.save(g.project_path(args.output),result)
    print(json.dumps({"passed":result["passed"],"check_count":len(result["checks"]),"failed":[key for key,value in result["checks"].items() if not value]}))
    if not result["passed"]: raise SystemExit(1)


if __name__=="__main__": main()
