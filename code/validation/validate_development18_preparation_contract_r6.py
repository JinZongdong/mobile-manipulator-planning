"""Tiny metadata fixtures only; no real pilot ledger or runtime module import."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import unittest
import prepare_adopted_feedback_development18_r6 as p


class PreparationContracts(unittest.TestCase):
    def setUp(self):
        self.req, self.prior = p.read(p.NORM), p.read(p.V2)
        cases = [dict(implementation="r3", seed=s, mode=m, single=False, label=l, hash_seed=0, query_delay_ms=0.)
            for s, m, l in p.EXPECTED]
        sources = {"fixture_%03d.py" % i: "a" * 64 for i in range(414)}
        self.graph = p.digest(sources)
        self.protocol = {"source_sha256": sources, "cases": cases, "dataset_role": "observed_development_regression_not_new_test"}
        self.plan = {"cases": cases, "role": self.protocol["dataset_role"], "wall_budget_s_per_case": 1800., "native_timeout_s_per_case": 1800.}
        self.summary = {"complete": True, "passed": True, "rows": [{"spec": c} for c in cases]}
        self.progress = {"complete": True, "rows": deepcopy(self.summary["rows"])}
        self.audit = {"complete": True, "completed_case_count": 5, "registered_case_count": 5,
            "evidence_integrity_passed": True, "pilot_acceptance_observed": True, "original_summary_passed": True,
            "all_expected_typed_branches_observed": True, "auditor_sha256": p.PILOT_AUDITOR_SHA,
            "postclose_receipt_reader_sha256": p.SETTLE_READER_SHA, "original_failed_D5_audit_sha256": p.D5_SHA,
            "original_formal_failed_ledger_sha256": p.FORMAL_SHA, "original_failures_reclassified": False,
            "canonical_expected_branches": {str(s): True for s in (1734953015,1614255207,1759251300)},
            "final_checks": {"synthetic_metadata_fixture_only": True}, "source_graph_sha256": self.graph,
            "source_sha256": sources, "rows": [{"spec": c, "original_native_qualified": True,
                "original_task_complete": True, "raw_report_present": True, "evidence_integrity_passed": True} for c in cases]}

    def check(self):
        return p.closed_pilot_checks(self.audit, self.protocol, self.plan, self.summary, self.progress, graph=self.graph)

    def test_pending_normative_18_prefix_and_parent_chain(self):
        cases = p.normative_cases(self.req, self.prior)
        self.assertEqual(len(cases), 18)
        self.assertEqual(len({c["seed"] for c in cases}), 16)
        self.assertEqual(cases[-1]["seed"], 1620910534)

    def test_small_synthetic_complete_metadata_contract(self):
        self.assertEqual(self.check(), self.protocol["source_sha256"])

    def test_open_prefix_or_failed_pilot_is_rejected(self):
        for field, value in (("complete", False), ("completed_case_count", 2), ("pilot_acceptance_observed", False),
                ("original_summary_passed", None), ("all_expected_typed_branches_observed", False),
                ("evidence_integrity_passed", False)):
            with self.subTest(field=field):
                original = self.audit[field]; self.audit[field] = value
                with self.assertRaises(ValueError): self.check()
                self.audit[field] = original

    def test_native_or_real_task_or_row_integrity_false_cannot_hide_behind_aggregate(self):
        for field in ("original_native_qualified", "original_task_complete", "raw_report_present", "evidence_integrity_passed"):
            with self.subTest(field=field):
                self.audit["rows"][0][field] = False
                with self.assertRaises(ValueError): self.check()
                self.audit["rows"][0][field] = True

    def test_false_canonical_or_final_closure_rejected(self):
        self.audit["canonical_expected_branches"]["1734953015"] = False
        with self.assertRaises(ValueError): self.check()
        self.audit["canonical_expected_branches"]["1734953015"] = True
        self.audit["final_checks"]["synthetic_metadata_fixture_only"] = None
        with self.assertRaises(ValueError): self.check()

    def test_wrong_source_or_changed_original_failure_identity_rejected(self):
        self.audit["source_graph_sha256"] = "0" * 64
        with self.assertRaises(ValueError): self.check()
        self.audit["source_graph_sha256"] = self.graph
        self.audit["original_failed_D5_audit_sha256"] = "0" * 64
        with self.assertRaises(ValueError): self.check()

    def test_old_root_bytes_or_missing_helper_do_not_satisfy_adoption(self):
        self.assertFalse(p.root_source_matches(self.protocol["source_sha256"], lambda name: "b" * 64))
        self.assertFalse(p.root_source_matches(self.protocol["source_sha256"], lambda name: None))

    def test_changed_prefix_or_append_order_rejected(self):
        self.req["fixed_case_order"][0], self.req["fixed_case_order"][1] = self.req["fixed_case_order"][1], self.req["fixed_case_order"][0]
        with self.assertRaises(ValueError): p.normative_cases(self.req, self.prior)
        self.req = p.read(p.NORM)
        self.req["fixed_case_order"][-1], self.req["fixed_case_order"][-2] = self.req["fixed_case_order"][-2], self.req["fixed_case_order"][-1]
        with self.assertRaises(ValueError): p.normative_cases(self.req, self.prior)

    def test_too_few_cases_or_filled_result_or_weakened_gate_rejected(self):
        for mutation in (lambda r: r["fixed_case_order"].pop(),
                lambda r: r["fixed_case_order"][-1].update(status="passed", actual_result=True),
                lambda r: r["hard_acceptance_requirements"].update(strict_outer_wall_budget_s_per_case=1900.)):
            with self.subTest(mutation=mutation):
                self.req = p.read(p.NORM); mutation(self.req)
                with self.assertRaises(ValueError): p.normative_cases(self.req, self.prior)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    names = (Path(__file__).name, "prepare_adopted_feedback_development18_r6.py",
        "output/research/ub4_r6/development_acceptance_requirements_v3.json")
    hashes = lambda: {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names}
    before = hashes()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PreparationContracts))
    after = hashes()
    report = {"role": "tiny_metadata_preparation_contracts_not_actual_pilot_acceptance_or_plan_preparation",
        "passed": result.wasSuccessful() and before == after, "tests": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors), "source_before": before, "source_after": after,
        "actual_pilot_ledger_or_case_read": False, "actual_batch_plan_created": False,
        "runtime_module_Env_model_FK_or_physics_imported_or_executed": False}
    out = root / "output/research/ub4_r6/components/development18_preparation_metadata_contract_v1.json"
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
    print(json.dumps(report, ensure_ascii=True))
    raise SystemExit(0 if report["passed"] else 1)
