"""Metadata-only gate/preparation for eighteen observed full-task regressions.

Do not run during the five pilots. This entry never launches physics or
selects seeds. Preparation requires an externally pinned closed successful
five-pilot audit and the exact same source bytes actually adopted into ROOT.
"""
from pathlib import Path
import argparse
import hashlib
import importlib
import json

ROOT = Path(__file__).resolve().parent
NORM = ROOT / "output/research/ub4_r6/development_acceptance_requirements_v3.json"
NORM_SHA = "9ff3ed76c63e9ae52c6501d75ff39bd8ae998c92999eb023d44771aa546c46cc"
V2 = NORM.with_name("development_acceptance_requirements_v2.json")
V2_SHA = "d70fadd6d488c60d04c9b5a798915487ad321e0e0aa482a707d9ce031929dbc3"
V1 = NORM.with_name("development_acceptance_requirements_v1.json")
V1_SHA = "012cbf4ba4705ca3f03bb6e9a375103de7a758a5956eb8f2c1e1807a203f466f"
PILOT_SOURCE = ROOT / "output/r6_feedback_recovery_next/source"
PILOT = PILOT_SOURCE / "output/research/ub4_r6/development/feedback_recovery_five414_v1"
OUT = "output/research/ub4_r6/development/finalD6_414_fixed18_v1"
FORMAL_AUDIT = ROOT / "output/research/ub4_r6/diagnostics/finalD4_414_formal24_independent_audit_v1.json"
FORMAL_SHA = "b6350b53006a58979dfadb1bbb0d495733c5ed7df27352d7fbfa7a69241534b8"
D5_AUDIT = ROOT / "output/research/ub4_r6/diagnostics/bounded_recovery_five414_independent_audit_v1.json"
D5_SHA = "1bac5c382a7226c733a59b0d10da67dbe5cf8be64b36558cf1611c5154319356"
PILOT_AUDITOR_SHA = "04aedd771d0c16c8384b5a7d4ea748bf4aad0c963a56c775ff0121bbb9adbc24"
SETTLE_READER_SHA = "e1c69f6a03e98b6abb89d785f6c466ea1f9df2fc7ccbbf5a5fd39e0d17e46729"
EXPECTED = ((714243693, "truth_assisted", "observed_former_D4_truth07_714243693"),
    (1620910534, "rgb_physical", "observed_former_D4_rgb02_1620910534"),
    (1734953015, "truth_assisted", "observed_truth_1734953015_continuous_exit"),
    (1614255207, "truth_assisted", "observed_truth_1614255207_original_exit"),
    (1759251300, "rgb_physical", "observed_rgb_1759251300_original_exit"))


def need(value, reason):
    if value is not True:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON: " + value)))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def root_source_matches(sources, current_sha):
    return all(current_sha(name) == pin for name, pin in sources.items())


def normative_cases(req, prior):
    rows = req.get("fixed_case_order")
    need(req.get("revision") == 3 and req.get("original_v2_sha256") == V2_SHA
        and req.get("original_v1_sha256") == prior.get("original_v1_sha256") == V1_SHA,
        "Normative parent hash chain changed")
    need(isinstance(rows, list) and len(rows) == 18 and rows[:16] == prior.get("fixed_case_order")
        and req.get("expected_case_count") == 18 and req.get("expected_distinct_layout_count") == 16
        and req.get("expected_requested_target_total") == 54
        and len({row["seed"] for row in rows}) == 16,
        "The original sixteen prefix/order plus eighteen/sixteen/fifty-four scope must remain exact")
    need([(r["seed"], r["mode"], r["label"]) for r in rows[16:]] == list(EXPECTED[:2])
        and all(r.get("status") == "pending" and r.get("actual_result") is None and r.get("single") is False for r in rows)
        and req.get("status") == "pending" and req.get("overall_acceptance_result") is None
        and req.get("requested_target_count_per_case") == 3,
        "Normative specification is pending only; no result may be filled into it")
    need(req.get("hard_acceptance_requirements") == prior.get("hard_acceptance_requirements")
        and req.get("seed_102679_repeatability_requirements") == prior.get("seed_102679_repeatability_requirements"),
        "Original hard gates or repeatability requirements changed")
    canonical = req.get("canonical_actual_branch_requirements", {})
    need([(x.get("seed"), x.get("mode")) for x in canonical.get("cases", [])] ==
        [(1734953015, "truth_assisted"), (1614255207, "truth_assisted"), (1759251300, "rgb_physical")]
        and canonical.get("native_success_without_expected_branch_is_insufficient") is True,
        "All three actual canonical checkpoints remain mandatory")
    return [dict(implementation="r3", seed=r["seed"], mode=r["mode"], single=False, label=r["label"],
        hash_seed=int(r["python_hash_seed"]), query_delay_ms=r["development_delay_perturbation_ms"]) for r in rows]


def closed_pilot_checks(audit, protocol, plan, summary, progress, *, graph):
    expected = [dict(implementation="r3", seed=s, mode=m, single=False, label=l, hash_seed=0, query_delay_ms=0.)
        for s, m, l in EXPECTED]
    need(audit.get("complete") is True and audit.get("completed_case_count") == audit.get("registered_case_count") == 5
        and audit.get("evidence_integrity_passed") is True and audit.get("pilot_acceptance_observed") is True
        and audit.get("original_summary_passed") is True and audit.get("all_expected_typed_branches_observed") is True,
        "Wait for all five actual native, independent, and expected-branch gates; a prefix or failed pilot cannot prepare eighteen")
    need(audit.get("auditor_sha256") == PILOT_AUDITOR_SHA and audit.get("postclose_receipt_reader_sha256") == SETTLE_READER_SHA
        and audit.get("original_failed_D5_audit_sha256") == D5_SHA
        and audit.get("original_formal_failed_ledger_sha256") == FORMAL_SHA
        and audit.get("original_failures_reclassified") is False,
        "Reviewed independent producer or original failed history identity differs")
    need(audit.get("canonical_expected_branches") == {str(s): True for s in (1734953015, 1614255207, 1759251300)}
        and isinstance(audit.get("final_checks"), dict) and bool(audit["final_checks"])
        and all(value is True for value in audit["final_checks"].values()), "Independent final closure/typed checks are incomplete")
    sources = protocol.get("source_sha256")
    need(isinstance(sources, dict) and len(sources) == 414 and digest(sources) == graph == audit.get("source_graph_sha256")
        and audit.get("source_sha256") == sources, "Closed pilot source graph differs")
    need(all(isinstance(n, str) and n and ":" not in n and "\\" not in n
        and not Path(n).is_absolute() and all(p not in ("", ".", "..") for p in n.split("/"))
        for n in sources), "Pilot source paths must remain inside the declared Root")
    need(protocol.get("cases") == plan.get("cases") == expected
        and protocol.get("dataset_role") == plan.get("role") == "observed_development_regression_not_new_test"
        and plan.get("wall_budget_s_per_case") == plan.get("native_timeout_s_per_case") == 1800,
        "Fixed observed pilot specifications or supervision budget changed")
    rows = audit.get("rows")
    need(isinstance(rows, list) and len(rows) == 5 and [r.get("spec") for r in rows] == expected
        and all(r.get("original_native_qualified") is True and r.get("original_task_complete") is True
            and r.get("raw_report_present") is True and r.get("evidence_integrity_passed") is True for r in rows),
        "Each actual original native full task must be qualified; aggregate flags alone are insufficient")
    need(summary.get("complete") is True and progress.get("complete") is True and summary.get("passed") is True
        and summary.get("rows") == progress.get("rows") and len(summary.get("rows", [])) == 5
        and [r.get("spec") for r in summary["rows"]] == expected,
        "Original five-case summary/progress are not genuinely closed and successful")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "prepare"))
    parser.add_argument("--pilot-audit", type=Path, required=True)
    parser.add_argument("--expected-pilot-audit-sha256", required=True)
    parser.add_argument("--expected-source-graph-sha256", required=True)
    args = parser.parse_args()
    need(sha(NORM) == NORM_SHA and sha(V2) == V2_SHA and sha(V1) == V1_SHA, "Normative bytes changed")
    cases = normative_cases(read(NORM), read(V2))
    audit_path = args.pilot_audit.resolve(strict=True)
    need(audit_path.is_relative_to(ROOT) and sha(audit_path) == args.expected_pilot_audit_sha256,
        "Explicit closed independent pilot audit byte pin required")
    audit = read(audit_path)
    protocol_path, plan_path = PILOT / "protocol.json", PILOT / "plan.json"
    protocol, plan = read(protocol_path), read(plan_path)
    summary, progress = read(PILOT / "summary.json"), read(PILOT / "progress.json")
    sources = closed_pilot_checks(audit, protocol, plan, summary, progress, graph=args.expected_source_graph_sha256)
    need(sha(protocol_path) == audit["protocol_sha256"] == plan["reference_protocol_sha256"]
        and sha(plan_path) == audit["plan_sha256"] == summary["plan_sha256"] == progress["plan_sha256"]
        and sha(PILOT / "source_bundle.zip") == audit["bundle_sha256"] == protocol["source_bundle_sha256"],
        "Actual pilot protocol/plan/source bundle/summary byte binding differs")
    need(sha(FORMAL_AUDIT) == FORMAL_SHA and read(FORMAL_AUDIT)["original_formal_qualification_observed"] is False
        and sha(D5_AUDIT) == D5_SHA and read(D5_AUDIT)["pilot_acceptance_observed"] is False,
        "Original failed formal or D5 facts changed")
    # Physical adoption is verified by current ROOT file bytes, never by a
    # boolean flag or a path pointing at the still-isolated pilot source.
    need(root_source_matches(sources, lambda n: sha(ROOT / n)
        if (ROOT / n).is_file() and not (ROOT / n).is_symlink() and (ROOT / n).resolve().is_relative_to(ROOT) else None),
        "Root has not adopted the exact reviewed closed-pilot scientific source")
    need(not (ROOT / OUT).exists(), "Preserve earlier eighteen-case output")
    if args.action == "check":
        print(json.dumps({"metadata_preconditions_passed": True, "prepared": False, "executed": False,
            "source_graph_sha256": args.expected_source_graph_sha256, "case_count": 18, "targets": 54}))
        return
    # Definitions/imports and existing protocol writer only; no Env/model/FK,
    # worker, renderer, physical step, or random-seed generator is called.
    v = importlib.import_module("validation_ub4_r6")
    need(v.ROOT.resolve() == ROOT and Path(v.__file__).resolve() == ROOT / "validation_ub4_r6.py"
        and v.source_snapshot() == sources and all(sources.get(n) == p for n, p in v.old_source_pins().items()),
        "Actual Root closure/runtime origin or original339 differs")
    need([v.normalize_spec(c) for c in cases] == cases, "Original native normalization differs")
    prepared = v._write_protocol(OUT, cases, "observed_development_regression_not_new_test")
    need(v.verify_plan(ROOT / prepared["plan"])["passed"] is True, "Prepared eighteen-case source identity failed")
    binding = {"role": "eighteen_fixed_observed_development_requirements_not_new_holdout",
        "requirements_path": NORM.relative_to(ROOT).as_posix(), "requirements_sha256": NORM_SHA,
        "original_v2_sha256": V2_SHA, "original_v1_sha256": V1_SHA,
        "same_original_sixteen_specs_and_order": True, "append_only_two_previously_observed_specs": True,
        "case_count": 18, "distinct_observed_layout_count": 16, "targets_per_case": 3, "requested_targets_total": 54,
        "source_graph_sha256": args.expected_source_graph_sha256,
        "execution_plan_sha256": prepared["plan_sha256"], "accepted_pilot_audit_path": audit_path.relative_to(ROOT).as_posix(),
        "accepted_pilot_audit_sha256": args.expected_pilot_audit_sha256,
        "original_failed_formal_audit_sha256": FORMAL_SHA, "original_failed_D5_audit_sha256": D5_SHA,
        "preparation_producer_sha256": sha(Path(__file__)), "paper_release_promoted": False,
        "external_independent_reproduction": False, "new_random_seed_selection": False}
    v.save(ROOT / OUT / "requirements_binding.json", binding)
    print(json.dumps(prepared, ensure_ascii=True))


if __name__ == "__main__":
    main()
