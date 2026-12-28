"""Read-only closed-row audit of the additive eighteen observed D6 tasks.

The caller supplies the isolated source root and all plan/source byte pins.
This tool reuses the reviewed native binding and geometry evidence readers;
it never launches a worker, model, renderer, physical step, or new seed.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import zipfile
from audit_postclose_settle_receipts_r6 import evaluate as postclose_evaluate

WORKSPACE = Path(__file__).resolve().parent
FORMAL_AUDIT = WORKSPACE / "output/research/ub4_r6/diagnostics/finalD4_414_formal24_independent_audit_v1.json"
FORMAL_PIN = "b6350b53006a58979dfadb1bbb0d495733c5ed7df27352d7fbfa7a69241534b8"
READER_PIN = "b7f59cdd860069a2fd536471443934ba93c9c16be5c15b2ae377b544c55838fd"
LEGACY_PIN = "f1b9acab65572e9c9d9411b5ac88379ff17d155b2aa6d7f7785c2ee065e32296"
D5_AUDIT = WORKSPACE / "output/research/ub4_r6/diagnostics/bounded_recovery_five414_independent_audit_v1.json"
D5_PIN = "1bac5c382a7226c733a59b0d10da67dbe5cf8be64b36558cf1611c5154319356"
NORM = WORKSPACE / "output/research/ub4_r6/development_acceptance_requirements_v3.json"
NORM_PIN = "9ff3ed76c63e9ae52c6501d75ff39bd8ae998c92999eb023d44771aa546c46cc"
V2 = NORM.with_name("development_acceptance_requirements_v2.json")
V2_PIN = "d70fadd6d488c60d04c9b5a798915487ad321e0e0aa482a707d9ce031929dbc3"
D4_PROTOCOL = WORKSPACE / "output/research/ub4_r6/paired_holdout_finalD4_414_v1/protocol.json"
D4_PROTOCOL_PIN = "d9f7f4427faf2c9905d55ee2f3077628614ccc514128035e0fd19f6afe4a6bd4"
D4_BUNDLE = D4_PROTOCOL.parent / "source_bundle.zip"
D4_BUNDLE_PIN = "488ddd426327e6422fbefa932f47a3b117bb8844b432407a335a64a19c8330d9"
D6_PILOT = WORKSPACE / "output/research/ub4_r6/diagnostics/feedback_recovery_five414_independent_audit_v1.json"
D6_PILOT_PIN = "ad36c64a08fde2a906d51ab40ad6448e849bc540347fdb771e0c48678ab1105c"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def need(value, message):
    if value is not True:
        raise ValueError(message)


def expected_branch(row, legacy):
    seed = row["spec"]["seed"]
    if seed not in (1734953015, 1614255207, 1759251300):
        return None
    primitive = legacy.STRICT20 if seed == 1734953015 else legacy.ORIGINAL67
    return any(event.get("primitive") == primitive and event.get("checkpoint_verified") is True
        and event.get("parent_plan_and_drive_returned_true") is True
        and event.get("replan_completion_verified") is True
        and bool(event.get("successful_checkpoint_additional_recomputation"))
        and all(v is True for v in event["successful_checkpoint_additional_recomputation"].values())
        and (primitive != legacy.STRICT20 or (bool(event.get("continuous_geometry_and_dispatch_checks"))
            and all(v is True for v in event["continuous_geometry_and_dispatch_checks"].values())))
        for event in (row.get("candidate_additional_evidence", {}).get("typed_checkpoint_evidence") or []))


def normative_cases(req, prior):
    rows = req["fixed_case_order"]
    need(req.get("revision") == 3 and req.get("original_v2_sha256") == V2_PIN and len(rows) == 18
         and rows[:16] == prior["fixed_case_order"] and len({r["seed"] for r in rows}) == 16
         and [(r["seed"], r["mode"]) for r in rows[16:]] == [(714243693, "truth_assisted"), (1620910534, "rgb_physical")],
         "Exact original sixteen plus two observed tasks required")
    return [{"implementation": "r3", "seed": r["seed"], "mode": r["mode"], "single": False,
             "label": r["label"], "hash_seed": int(r["python_hash_seed"]),
             "query_delay_ms": r["development_delay_perturbation_ms"]} for r in rows]


def repeatability(rows, base, reader):
    selected = [r for r in rows if r["spec"]["seed"] == 102679]
    if len(selected) != 3:
        return {"complete": False, "passed": None, "unknown_not_imputed_success": True}
    native = [reader(base / "cases" / (r["spec"]["label"] + ".result.json")) for r in selected]
    semantic = [r["semantic_sha256_recomputed"] for r in selected]
    physics = [r["decision_physics_sha256_recomputed"] for r in selected]
    cache = [(n.get("initial_layout_cache") or {}).get("sha256") for n in native]
    tokens = [n.get("run_token") for n in native]
    passed = all(r["original_native_qualified"] is True and r["evidence_integrity_passed"] is True for r in selected) \
        and all(isinstance(x, str) and x for x in semantic + physics + cache + tokens) \
        and len(set(semantic)) == len(set(physics)) == len(set(cache)) == 1 and len(set(tokens)) == 3
    return {"complete": True, "passed": passed, "semantic_sha256": semantic, "decision_physics_sha256": physics,
            "layout_cache_sha256": cache, "three_unique_owned_run_tokens": len(set(tokens)) == 3,
            "raw_PIDs_wall_times_hashseed_and_cache_annotations_not_normalized": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source-root", "plan", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("expected-plan-sha256", "expected-protocol-sha256", "expected-bundle-sha256", "expected-source-graph-sha256"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    root, plan_path, out = args.source_root.resolve(), args.plan.resolve(), args.output.resolve()
    need(root == WORKSPACE, "The full eighteen must use the actually adopted current Root source")
    need(plan_path.is_relative_to(root) and plan_path.name == "plan.json", "Plan must belong to isolated source")
    need(out.is_relative_to(WORKSPACE / "output/research/ub4_r6/diagnostics") and not out.exists(), "Preserve existing diagnostic output")
    need(sha(FORMAL_AUDIT) == FORMAL_PIN, "Original closed formal failure changed")
    need(sha(D5_AUDIT) == D5_PIN, "Original rejected D5 ledger changed")
    need(sha(NORM) == NORM_PIN and sha(V2) == V2_PIN and sha(D6_PILOT) == D6_PILOT_PIN
         and sha(D4_PROTOCOL) == D4_PROTOCOL_PIN and sha(D4_BUNDLE) == D4_BUNDLE_PIN,
         "Normative, accepted pilot, or archived original D4 identity changed")
    need(sha(WORKSPACE / "audit_finalD4_414_formal24_r6.py") == READER_PIN, "Reviewed audit reader changed")
    sys.path.insert(0, str(root))
    # The reused independent readers are intentionally from WORKSPACE; all
    # imported runtime components and their private adapters must be isolated.
    f = importlib.import_module("audit_finalD4_414_formal24_r6")
    s = f.s
    v = importlib.import_module("validation_ub4_r6")
    need(Path(v.__file__).resolve() == root / "validation_ub4_r6.py" and v.ROOT.resolve() == root,
         "Validator came from another source root")
    base = plan_path.parent
    protocol_path = base / "protocol.json"
    protocol, plan = s.read(protocol_path), s.read(plan_path)
    pins = protocol["source_sha256"]
    graph = args.expected_source_graph_sha256
    binding_path = base / "requirements_binding.json"
    binding = s.read(binding_path)
    need(binding.get("requirements_sha256") == NORM_PIN and binding.get("source_graph_sha256") == graph
         and binding.get("execution_plan_sha256") == args.expected_plan_sha256
         and binding.get("accepted_pilot_audit_sha256") == D6_PILOT_PIN
         and binding.get("original_failed_formal_audit_sha256") == FORMAL_PIN
         and binding.get("original_failed_D5_audit_sha256") == D5_PIN
         and binding.get("case_count") == 18 and binding.get("distinct_observed_layout_count") == 16
         and binding.get("requested_targets_total") == 54 and binding.get("targets_per_case") == 3
         and binding.get("same_original_sixteen_specs_and_order") is True
         and binding.get("append_only_two_previously_observed_specs") is True,
         "Normative requirements binding belongs to another protocol or accepted source")
    binding_pin = sha(binding_path)
    need(sha(plan_path) == args.expected_plan_sha256 and sha(protocol_path) == args.expected_protocol_sha256
         and (base / "protocol.sha256").read_text(encoding="ascii").strip() == args.expected_protocol_sha256,
         "External plan/protocol byte pins differ")
    need(f.compact(pins) == graph and len(pins) == 414 and pins.get("legacy_body_axis_exit_r6.py") == LEGACY_PIN,
         "Reviewed source graph or unchanged canonical checkpoint helper differs")
    need(plan["reference_protocol_sha256"] == args.expected_protocol_sha256
         and plan["cases"] == protocol["cases"] == normative_cases(s.read(NORM), s.read(V2)),
         "Only the eighteen normative observed complete tasks are allowed")
    need(plan["role"] == protocol["dataset_role"] == "observed_development_regression_not_new_test"
         and plan["wall_budget_s_per_case"] == plan["native_timeout_s_per_case"] == 1800., "Observed role or wall budget changed")
    bundle = base / "source_bundle.zip"
    need(sha(bundle) == args.expected_bundle_sha256 == protocol["source_bundle_sha256"], "Source bundle byte pin differs")
    with zipfile.ZipFile(bundle) as archive:
        need(len(archive.namelist()) == len(set(archive.namelist())) == 414 and set(archive.namelist()) == set(pins)
             and all(hashlib.sha256(archive.read(n)).hexdigest() == p for n, p in pins.items()), "Bundle members differ")
    original_audit = s.read(FORMAL_AUDIT)
    need(original_audit["complete"] is True and original_audit["audit_evidence_integrity_passed"] is True
         and original_audit["original_formal_qualification_observed"] is False,
         "Original independent failed audit missing")
    original_source = s.read(D4_PROTOCOL)["source_sha256"]
    with zipfile.ZipFile(D4_BUNDLE) as archive:
        need(len(archive.namelist()) == len(set(archive.namelist())) == 414 and set(archive.namelist()) == set(original_source)
             and all(hashlib.sha256(archive.read(n)).hexdigest() == p for n, p in original_source.items()),
             "Original D4 archived source members changed; current Root may legally be D6")
    pilot = s.read(D6_PILOT)
    need(pilot["complete"] is True and pilot["pilot_acceptance_observed"] is True
         and pilot["evidence_integrity_passed"] is True and pilot["source_sha256"] == pins,
         "Full eighteen source must equal the independently accepted five pilots")
    own_pin = sha(Path(__file__))
    settle_reader = WORKSPACE / "audit_postclose_settle_receipts_r6.py"
    settle_pin = sha(settle_reader)

    def source_identity(_):
        actual = {n: sha(root / n) for n in pins}
        old = v.old_source_pins()
        return {"adopted_ROOT414_current_bytes": actual == pins and f.compact(actual) == graph,
            "original339_subset_bytes": len(old) == 339 and all(actual.get(n) == p for n, p in old.items()),
            "original_Root_D4_protocol_and_archived_source_unchanged": sha(D4_PROTOCOL) == D4_PROTOCOL_PIN and sha(D4_BUNDLE) == D4_BUNDLE_PIN,
            "closed_first_formal_failure_ledger_unchanged": sha(FORMAL_AUDIT) == FORMAL_PIN}, s.digest(actual)

    s.ROOT, s.BASE, s.PROTOCOL_SHA, s.PLAN_SHA = root, base, args.expected_protocol_sha256, args.expected_plan_sha256
    s.source_identity = source_identity
    f.ROOT, f.source_identity, f.GRAPH_SHA = root, source_identity, graph
    v.configure_private_helpers(plan["role"])
    modules = {name: importlib.import_module(name) for name in
        ("main_ub4_9_r6", "legacy_body_axis_exit_r6", "postplacement_rgb_epoch_r6",
         "departure_readiness_r6", "pick_navigation_recovery_r6", "task_manipulation_r6", "nav", "sim", "control")}
    origins = {name: str(Path(module.__file__).resolve()) for name, module in modules.items()}
    need(all(Path(value) == root / (name + ".py") for name, value in origins.items()), "Foreign runtime module origin")
    for module, original, alias, anchors in (
        (v.parent, "validation_ub4_r5", "_r6_private_R5_adapter", ("worker", "freeze", "run_case", "report_checks")),
        (v.engine, "validation_ub4_r3", "_ub4_r4_isolated_process_engine", ("historical_seeds", "worker_binding_checks", "run_case", "emit_worker_handshake", "layout_input"))):
        origins[alias] = f.private_facade_origin(module, original_name=original, allowed_file_override="validation_ub4_r6",
            expected_module_name=alias, anchors=anchors, source_pins=pins)
        need(origins[alias]["actual_ROOT_origin"], "Foreign private adapter or original compiled code")
    need(v.engine.run_case is v._native_run_case and v.engine.report_checks is v.report_checks
         and v.engine.source_snapshot is v.source_snapshot and v.engine.semantic_payload is v.semantic_payload
         and v.engine.decision_physics_payload is v.decision_physics_payload and v.worker is v.parent.worker,
         "Private R6 override binding changed")
    need(all(source_identity(protocol)[0].values()) and v.source_snapshot() == pins
         and v.verify_plan(plan_path)["passed"] is True, "Initial source/closure or original plan verification failed")
    ctx = {"base": base, "protocol": protocol, "plan": plan, "validator": v, "plan_sha256": args.expected_plan_sha256}
    rows, seals = [], []

    def stable():
        return sha(plan_path) == args.expected_plan_sha256 and sha(protocol_path) == args.expected_protocol_sha256 \
            and sha(bundle) == args.expected_bundle_sha256 and sha(Path(__file__)) == own_pin \
            and sha(WORKSPACE / "audit_finalD4_414_formal24_r6.py") == READER_PIN \
            and sha(settle_reader) == settle_pin and sha(D5_AUDIT) == D5_PIN \
            and sha(NORM) == NORM_PIN and sha(V2) == V2_PIN and sha(D6_PILOT) == D6_PILOT_PIN \
            and sha(binding_path) == binding_pin \
            and all(sha(WORKSPACE / n) == pin for n, pin in f.HELPER_PINS.items()) \
            and v.supervisor_source_hashes() == plan["guard_source_sha256"] and all(source_identity(protocol)[0].values())

    def save(complete=False, final=None, original=None):
        integrity = all(r["evidence_integrity_passed"] is True for r in rows) and (final is None or all(final.values()))
        branches = {str(r["spec"]["seed"]): expected_branch(r, modules["legacy_body_axis_exit_r6"]) for r in rows
                    if r["spec"]["seed"] in (1734953015, 1614255207, 1759251300)}
        repeats = repeatability(rows, base, s.read)
        record = {"role": "independent_closed_eighteen_observed_D6_tasks_not_new_holdout_or_external_reproduction",
            "source_root": str(root), "source_graph_sha256": graph, "source_sha256": pins,
            "plan_sha256": args.expected_plan_sha256, "protocol_sha256": args.expected_protocol_sha256,
            "bundle_sha256": args.expected_bundle_sha256, "auditor_sha256": own_pin,
            "reused_reader_sha256": READER_PIN, "runtime_module_origins": origins,
            "postclose_receipt_reader_sha256": settle_pin, "original_failed_D5_audit_sha256": D5_PIN,
            "original_formal_failed_ledger_sha256": FORMAL_PIN, "completed_case_count": len(rows), "registered_case_count": 18,
            "requirements_sha256": NORM_PIN, "accepted_five_pilot_audit_sha256": D6_PILOT_PIN,
            "requirements_binding_sha256": binding_pin,
            "seed102679_repeatability": repeats,
            "complete": complete, "evidence_integrity_passed": integrity, "rows": rows, "final_checks": final,
            "canonical_expected_branches": branches, "all_expected_typed_branches_observed": len(branches) == 3 and all(branches.values()),
            "original_summary_passed": None if original is None else original["passed"],
            "development18_candidate_acceptance_observed": complete and integrity and original is not None and original["passed"] is True
                and repeats.get("passed") is True
                and len(branches) == 3 and all(branches.values())
                and all(r["original_native_qualified"] is True for r in rows),
            "physics_or_new_seed_launched_by_auditor": False, "original_failures_reclassified": False}
        s.save(out, record)
        return record

    save()
    while True:
        try:
            progress = s.read(base / "progress.json")
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(30.)
            continue
        closed = f.admit_closed_prefix(progress, plan, args.expected_plan_sha256, seals)
        for index in range(len(rows), len(closed)):
            need(stable(), "Frozen candidate input/source changed")
            row = f.audit_closed_row(index, closed[index], ctx)
            row["adopted_ROOT_source_digest"] = row.pop("source406_digest", None)
            row["evidence_binding_checks"] = {k.replace("406", "adopted_ROOT414"): value for k, value in row["evidence_binding_checks"].items()}
            raw = s.read(base / "cases" / (row["spec"]["label"] + ".json")) \
                if row.get("complete_native_audit_available") is True and row["raw_report_present"] else None
            evidence, supports = f.candidate_evidence(row["spec"], raw, row["original_native_qualified"],
                body_reader=f.body_helpers.body_evidence, projection_reader=f.c_helpers.projection_evidence,
                legacy=modules["legacy_body_axis_exit_r6"], epoch=modules["postplacement_rgb_epoch_r6"], typed_reader=f.typed_helpers.typed_evidence)
            row["candidate_additional_evidence"] = evidence
            settle, settle_supports = postclose_evaluate(raw, row["original_native_qualified"])
            row["postclose_settle_receipt_evidence"] = settle
            row["evidence_binding_checks"].update({"positive_native_supported_by_recorded_certificates": supports,
                "positive_native_supported_by_recorded_postclose_receipts": settle_supports,
                "pinned_source_unchanged_after_additional_readers": stable()})
            row["evidence_integrity_passed"] = f.evidence_status(row["evidence_binding_checks"].values())
            rows.append(row)
            seals.append(s.digest(closed[index]))
            save()
            print(json.dumps({"closed_case": len(rows), "label": row["spec"]["label"],
                "original_native_qualified": row["original_native_qualified"], "integrity": row["evidence_integrity_passed"]}), flush=True)
        if (progress.get("complete") is True or isinstance(progress.get("finished_at"), str)) and (base / "summary.json").is_file():
            summary = s.read(base / "summary.json")
            recomputed = v.aggregate(protocol, summary["rows"], {"passed": True}, summary["keep_awake"])
            final = {"all_eighteen_original_closed": len(rows) == 18 and progress.get("complete") is True and summary.get("complete") is True,
                "summary_matches_registered_sealed_rows": summary["rows"] == closed and summary["plan_sha256"] == args.expected_plan_sha256,
                "original_aggregate_recomputed": all(summary.get(k) == value for k, value in recomputed.items()),
                "all_original_ten_artifacts_per_case_still_exact": f.original_artifacts_still_exact(rows,
                    lambda folder, name: sha(base / folder / name) if (base / folder / name).is_file() else None),
                "final_source_plan_bundle_original_failure_pins": stable() and v.source_snapshot() == pins,
                "supervisor_snapshot": v.supervisor_source_hashes() == plan["guard_source_sha256"]}
            record = save(len(rows) == 18, final, summary)
            print(json.dumps({"complete": record["complete"], "integrity": record["evidence_integrity_passed"],
                "development18_acceptance": record["development18_candidate_acceptance_observed"], "sha256": sha(out)}), flush=True)
            return 0 if record["evidence_integrity_passed"] else 1
        time.sleep(30.)


if __name__ == "__main__":
    raise SystemExit(main())
