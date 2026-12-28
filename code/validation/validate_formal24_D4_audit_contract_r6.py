"""Small in-memory auditor contracts: no formal plan, ledger or robot run."""
from __future__ import annotations

from copy import deepcopy
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import audit_finalD4_414_formal24_r6 as a


def synthetic_cases():
    # Symbolic fixture identities 0..11, never sampled or installed as seeds.
    return [{"implementation": alias, "seed": number, "mode": "truth_assisted" if number < 8 else "rgb_physical",
        "single": False, "label": f"synthetic_{number}_{alias}", "hash_seed": 0, "query_delay_ms": 0.}
        for number in range(12) for alias in ("r2", "r3")]


class Contracts(unittest.TestCase):
    def test_declared_private_facade_requires_original_spec_loader_pin_and_function_code(self):
        from types import ModuleType, SimpleNamespace
        source = b"def anchor():\n    return 1\n"
        with tempfile.TemporaryDirectory(prefix="private_facade_origin_") as temp:
            root = Path(temp).resolve()
            original, facade = root / "validation_ub4_r3.py", root / "validation_ub4_r6.py"
            facade.write_bytes(b"# synthetic runner facade, never executed\n")
            for mutation in ("valid", "foreign_spec", "foreign_loader", "wrong_file_alias", "wrong_name", "wrong_pin",
                             "foreign_code_filename", "spoofed_same_filename_different_code", "foreign_function_globals", "changed_source"):
                original.write_bytes(source)
                alias = "_synthetic_private_engine"
                module = ModuleType(alias)
                module.__file__ = str(facade)
                module.ROOT = root
                module.__spec__ = SimpleNamespace(name=alias, origin=str(original), loader=SimpleNamespace(path=str(original)))
                exec(compile(source, str(original), "exec", dont_inherit=True), module.__dict__)
                pins = {original.name: a.s.sha(original), facade.name: a.s.sha(facade)}
                if mutation == "foreign_spec": module.__spec__.origin = str(root.parent / "foreign.py")
                elif mutation == "foreign_loader": module.__spec__.loader.path = str(root.parent / "foreign.py")
                elif mutation == "wrong_file_alias": module.__file__ = str(original)
                elif mutation == "wrong_name": module.__name__ = "unregistered_private_alias"
                elif mutation == "wrong_pin": pins[original.name] = "f" * 64
                elif mutation == "foreign_code_filename": exec(compile(source, str(root.parent / "foreign.py"), "exec", dont_inherit=True), module.__dict__)
                elif mutation == "spoofed_same_filename_different_code": exec(compile(b"def anchor():\n    return 2\n", str(original), "exec", dont_inherit=True), module.__dict__)
                elif mutation == "foreign_function_globals":
                    other = {}; exec(compile(source, str(original), "exec", dont_inherit=True), other); module.anchor = other["anchor"]
                elif mutation == "changed_source": original.write_bytes(b"def anchor():\n    return 3\n")
                result = a.private_facade_origin(module, original_name="validation_ub4_r3",
                    allowed_file_override="validation_ub4_r6", expected_module_name=alias,
                    anchors=("anchor",), source_pins=pins, root=root)
                with self.subTest(mutation=mutation): self.assertIs(result["actual_ROOT_origin"], mutation == "valid")

    def test_actual_R6_private_facades_have_expected_alias_and_original_code(self):
        import validation_ub4_r6 as v
        v.configure_private_helpers(a.FORMAL_ROLE)
        # Only immutable protocol metadata and actual imported definitions;
        # no raw, progress, model, worker, historical scan or physics.
        protocol = a.s.read(a.ROOT / "output/research/ub4_r6/development/finalD4_414_fixed16_v1/protocol.json")
        origins = a.runtime_origins(v, {}, protocol["source_sha256"])
        self.assertTrue(all(row["actual_ROOT_origin"] for row in origins.values()))
        for name in ("validation_ub4_r3", "validation_ub4_r5"):
            self.assertEqual(origins[name]["origin_kind"], "declared_private_R6_runner_facade")
            self.assertEqual(Path(origins[name]["expected_file_override"]), a.ROOT / "validation_ub4_r6.py")
            self.assertTrue(all(origins[name]["checks"].values()))
            self.assertTrue(all(origins[name]["declared_R6_override_identity_checks"].values()))
            self.assertFalse(origins[name]["module_code_or_function_executed_by_origin_check"])

    def partial_timeout_fixture(self, directory, *, native_present):
        import validation_ub4_r6 as v
        spec = synthetic_cases()[1 if native_present else 0]
        spec = {**spec, "label": "synthetic_closed_missing_handshake" if native_present else "synthetic_closed_missing_native"}
        pin, protocol_pin = "a" * 64, "b" * 64
        guard = {"synthetic_guard.py": "c" * 64}
        plan = {"cases": [spec], "role": a.FORMAL_ROLE, "reference_protocol_sha256": protocol_pin, "guard_source_sha256": guard}
        request = {"schema_version": 1, "outer_token": "synthetic-token", "spec": spec,
            "output_root": "synthetic", "plan_path": "synthetic/plan.json", "plan_sha256": pin,
            "guard_sha256": guard, "reference_protocol_sha256": protocol_pin}
        wrapper = {"outer_token": request["outer_token"], "spec": spec, "worker_pid": 11, "worker_parent_pid": 0,
            "python_executable": sys.executable, "python_prefix": sys.prefix, "guard_sha256": guard,
            "plan_sha256": pin, "request_sha256": v.helpers.object_sha(request)}
        completion = {"outer_token": request["outer_token"], "spec": spec,
            "wrapper_handshake_sha256": v.helpers.object_sha(wrapper), "native_result_sha256": None,
            "cleanup_confirmed": True, "owned_children": [], "exception": None}
        native = {"spec": spec, "passed": False, "task_complete": None, "returncode": None,
            "timed_out": True, "wall_s": 1800.125, "summary": None, "checks": {}, "worker_handshake": None}
        outer = {"schema_version": 1, "spec": spec, "role": a.FORMAL_ROLE,
            "reference_protocol_sha256": protocol_pin,
            "outer_supervision": {"launcher_pid": 11, "elapsed_s": 1800.25, "startup_included": True,
                "outer_timed_out": True, "launcher_returncode": None, "strict_wall_passed": False,
                "termination": {"tree_termination_confirmed": True}},
            "cleanup_confirmed": True, "cleanup_unconfirmed": False,
            "native_result_present": native_present, "native_result_relative_path": "cases/" + spec["label"] + ".result.json",
            "native_result_sha256": None, "native_result_identity": False,
            "native_passed": False if native_present else None, "native_wall_s": native["wall_s"] if native_present else None,
            "strict_wall_passed": False, "supervision_passed": False, "source_and_guard_unchanged": True,
            "passed": False, "metadata_errors": []}
        payloads = {"outer": outer, "request": request, "wrapper_handshake": wrapper, "completion": completion,
            "started": {"spec": spec, "protocol_sha256": protocol_pin}}
        if native_present:
            payloads["native"] = native
        for key, value in payloads.items():
            folder, suffix = a.ARTIFACT_SUFFIXES[key]
            path = directory / folder / (spec["label"] + suffix)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding="utf-8")
        if native_present:
            native_path = directory / "cases" / (spec["label"] + ".result.json")
            completion["native_result_sha256"] = outer["native_result_sha256"] = a.s.sha(native_path)
        completion_path = directory / "outer" / (spec["label"] + ".wrapper.complete.json")
        completion_path.write_text(json.dumps(completion), encoding="utf-8")
        outer["wrapper_handshake_sha256"] = a.s.sha(directory / "outer" / (spec["label"] + ".wrapper.handshake.json"))
        outer["wrapper_completion_sha256"] = a.s.sha(completion_path)
        (directory / "outer" / (spec["label"] + ".outer.result.json")).write_text(json.dumps(outer), encoding="utf-8")
        (directory / "outer" / (spec["label"] + ".wrapper.log")).write_bytes(b"")
        if native_present:
            (directory / "cases" / (spec["label"] + ".log")).write_bytes(b"")
        recorded = {**outer, "native_summary": None, "native_task_complete": None,
            "R6_plan_byte_identity_before_and_after": True}
        return {"base": directory, "plan": plan, "plan_sha256": pin, "protocol": {}, "validator": v}, recorded

    def test_closed_timeout_missing_native_or_handshake_is_retained_unknown(self):
        for native_present in (False, True):
            with self.subTest(native_present=native_present), tempfile.TemporaryDirectory(prefix="audit_missing_native_") as temp:
                directory = Path(temp)
                ctx, recorded = self.partial_timeout_fixture(directory, native_present=native_present)
                with patch.object(a, "source_identity", return_value=({"synthetic_identity_only": True}, "d" * 64)), \
                     patch.object(a.s, "audit_row", side_effect=AssertionError("Full-native reader must not run on missing metadata")):
                    row = a.audit_closed_row(0, recorded, ctx)
                self.assertFalse(row["complete_native_audit_available"])
                self.assertIsNone(row["evidence_integrity_passed"])
                self.assertIn("handshake", row["missing_artifacts"])
                self.assertIsNone(row["artifact_sha256"]["handshake"])
                if native_present:
                    self.assertIs(row["original_native_qualified"], False)  # Actual result file value, not fabricated.
                    self.assertIsNotNone(row["artifact_sha256"]["native"])
                else:
                    self.assertIsNone(row["original_native_qualified"])
                    self.assertIsNone(row["artifact_sha256"]["native"])
                self.assertEqual(row["actual_outer_record"], {key: value for key, value in recorded.items()
                    if key not in {"native_summary", "native_task_complete", "R6_plan_byte_identity_before_and_after"}})
                self.assertFalse(row["recorded_outer_strict_wall_passed"])
                self.assertFalse(row["recorded_outer_supervision_passed"])
                self.assertEqual(row["strict_outer_wall_s"], 1800.25)
                self.assertIsNone(row["original_metrics"])
                self.assertIsNone(row["native_worker_process_binding_checks"])
                self.assertIsNone(row["semantic_sha256_recomputed"])

    def test_partial_timeout_ledger_schema_closes_without_native_false_or_physical_zero(self):
        with tempfile.TemporaryDirectory(prefix="audit_partial_schema_") as temp:
            directory = Path(temp)
            ctx, recorded = self.partial_timeout_fixture(directory, native_present=False)
            with patch.object(a, "source_identity", return_value=({"synthetic_identity_only": True}, "d" * 64)):
                row = a.audit_closed_row(0, recorded, ctx)
            ctx.update(initial_checks={"synthetic_fixture_identity": True}, initial_history={}, initial_development={},
                plan_path=a.ROOT / "synthetic_uncreated_plan.json", bundle_sha256="e" * 64,
                auditor_sha256=a.s.sha(a.__file__))
            target = directory / "negative_synthetic_schema_only.json"
            with patch.object(a, "OUT", target):
                report = a.write_ledger(ctx, [row], False, final={"original_incomplete_run_honest": True},
                    original={"passed": False}, recomputed={"passed": False})
            self.assertTrue(target.is_file())
            self.assertFalse(report["complete"])
            self.assertTrue(report["original_run_closed"])
            self.assertFalse(report["original_formal_qualification_observed"])
            self.assertFalse(report["audit_evidence_integrity_passed"])
            self.assertEqual(report["completed_case_count"], 1)
            self.assertEqual(report["partial_native_evidence_case_count"], 1)
            self.assertIsNone(report["rows"][0]["original_native_qualified"])
            self.assertIsNone(report["counts_by_alias"]["r2"]["objects_successful"])
            self.assertIsNone(report["auditor_exception"])
            self.assertFalse(a.OUT.exists())

    def test_exact_paired_eight_four_domain(self):
        self.assertTrue(all(a.paired_cases_checks(synthetic_cases()).values()))
        for mutation in ("missing", "duplicated_alias", "same_seed_cross_mode", "wrong_mode_balance", "single", "bool_seed", "bool_hash", "bool_delay"):
            cases = synthetic_cases()
            if mutation == "missing": cases.pop()
            elif mutation == "duplicated_alias": cases[1]["implementation"] = "r2"
            elif mutation == "same_seed_cross_mode": cases[-2]["seed"] = cases[-1]["seed"] = 0
            elif mutation == "wrong_mode_balance": cases[16]["mode"] = cases[17]["mode"] = "truth_assisted"
            elif mutation == "single": cases[0]["single"] = True
            elif mutation == "bool_seed": cases[0]["seed"] = False
            elif mutation == "bool_hash": cases[0]["hash_seed"] = False
            else: cases[0]["query_delay_ms"] = False
            with self.subTest(mutation=mutation):
                self.assertFalse(all(a.paired_cases_checks(cases).values()))

    def test_only_closed_registered_prefix_is_admitted(self):
        cases = synthetic_cases()
        plan, pin = {"cases": cases, "role": a.FORMAL_ROLE}, "a" * 64
        first = {"spec": cases[0], "native_passed": False}
        progress = {"plan_sha256": pin, "role": a.FORMAL_ROLE, "rows": [first], "complete": False}
        self.assertEqual(a.admit_closed_prefix(progress, plan, pin, []), [first])
        seals = [a.s.digest(first)]
        for mutation in ("shrink", "changed_closed", "out_of_order", "false_complete", "wrong_plan", "wrong_role", "bool_alias"):
            value = deepcopy(progress)
            if mutation == "shrink": value["rows"] = []
            elif mutation == "changed_closed": value["rows"][0]["native_passed"] = True
            elif mutation == "out_of_order": value["rows"][0]["spec"] = cases[1]
            elif mutation == "false_complete": value["complete"] = True
            elif mutation == "wrong_plan": value["plan_sha256"] = "b" * 64
            elif mutation == "wrong_role": value["role"] = "observed_development_regression_not_new_test"
            else: value["rows"][0]["spec"]["seed"] = False
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                a.admit_closed_prefix(value, plan, pin, seals)

    def test_baseline_does_not_call_D4_typed_or_projection_callbacks(self):
        def forbidden(*args):
            raise AssertionError("R5 baseline must not be required to report R6 features")
        evidence, consistent = a.candidate_evidence({"implementation": "r2", "mode": "rgb_physical"},
            {"physical_gate_failed": True}, False, body_reader=forbidden, projection_reader=forbidden,
            typed_reader=forbidden, legacy=None, epoch=None)
        self.assertFalse(evidence["applicable"])
        self.assertTrue(consistent)

    def test_positive_R6_claim_needs_body_and_three_same_original_epochs(self):
        spec = {"implementation": "r3", "mode": "rgb_physical"}
        raw = {"summary": {"successes": 3}, "ub4_r6_postplacement_rgb_reference": {"events": []}}
        body = {"reported": True, "original_helper_checks_recomputed": {"original": True}, "executions": []}
        for mutation, expected in (("valid", True), ("missing_body", False), ("empty_checks", False),
            ("bad_execution", False), ("only_two_epochs", False), ("bad_projection", False)):
            recorded_body = deepcopy(body)
            epochs = [{"projection_recomputed_passed": True} for _ in range(3)]
            if mutation == "missing_body": recorded_body["reported"] = False
            elif mutation == "empty_checks": recorded_body["original_helper_checks_recomputed"] = {}
            elif mutation == "bad_execution": recorded_body["executions"] = [{"independent_geometry_contract_certificate_recomputed": False}]
            elif mutation == "only_two_epochs": epochs.pop()
            elif mutation == "bad_projection": epochs[0]["projection_recomputed_passed"] = False
            _, consistent = a.candidate_evidence(spec, raw, True, body_reader=lambda *args: recorded_body,
                projection_reader=lambda *args: epochs, legacy=None, epoch=None)
            with self.subTest(mutation=mutation): self.assertIs(consistent, expected)

    def test_failure_or_incomplete_cannot_be_promoted(self):
        self.assertIsNone(a.qualification_observed(False, True, True, True))
        self.assertFalse(a.qualification_observed(False, False, False, True, run_closed=True))
        for values in ((True, False, True, True), (True, True, False, True), (True, True, True, False)):
            self.assertFalse(a.qualification_observed(*values))
        self.assertTrue(a.qualification_observed(True, True, True, True))

    def test_D4_successful_typed_checkpoint_requires_actual_controls_and_continuous_geometry(self):
        from types import SimpleNamespace
        helper = SimpleNamespace(STRICT20={"synthetic_typed": 20})
        body = {"reported": True, "original_helper_checks_recomputed": {"original": True}, "executions": []}
        original = {"primitive": helper.STRICT20, "checkpoint_verified": True,
            "successful_checkpoint_additional_recomputation": {"actual_tol_and_post_brake": True},
            "continuous_geometry_and_dispatch_checks": {"same_continuous_endpoint_and_original40_bridge": True}}
        for mutation in ("valid", "bad_control", "missing_control_checks", "bad_continuous", "missing_continuous_checks", "body_changed"):
            typed = deepcopy(original)
            returned_body = deepcopy(body)
            if mutation == "bad_control": typed["successful_checkpoint_additional_recomputation"]["actual_tol_and_post_brake"] = False
            elif mutation == "missing_control_checks": typed["successful_checkpoint_additional_recomputation"] = {}
            elif mutation == "bad_continuous": typed["continuous_geometry_and_dispatch_checks"]["same_continuous_endpoint_and_original40_bridge"] = False
            elif mutation == "missing_continuous_checks": del typed["continuous_geometry_and_dispatch_checks"]
            elif mutation == "body_changed": returned_body["reported"] = False
            _, consistent = a.candidate_evidence({"implementation": "r3", "mode": "truth_assisted"}, {}, True,
                body_reader=lambda *args: body, projection_reader=lambda *args: [], legacy=helper, epoch=None,
                typed_reader=lambda *args: (returned_body, [typed]))
            with self.subTest(mutation=mutation): self.assertIs(consistent, mutation == "valid")

    def test_untriggered_formal_branch_or_safe_failed_prefix_does_not_fake_success(self):
        from types import SimpleNamespace
        helper = SimpleNamespace(STRICT20={"synthetic_typed": 20})
        body = {"reported": True, "original_helper_checks_recomputed": {"original": True}, "executions": []}
        for typed in ([], [{"primitive": helper.STRICT20, "checkpoint_verified": False,
                            "continuous_geometry_and_dispatch_checks": {"no_unexpected_pivot_stop": False}}]):
            report, consistent = a.candidate_evidence({"implementation": "r3", "mode": "truth_assisted"}, {}, True,
                body_reader=lambda *args: body, projection_reader=lambda *args: [], legacy=helper, epoch=None,
                typed_reader=lambda *args: (body, typed))
            self.assertTrue(consistent)
            self.assertEqual(report["typed_checkpoint_evidence"], typed)
            self.assertTrue(report["unseen_formal_layout_not_required_to_trigger_an_observed_seed_specific_branch"])

    def test_actual_reader_missing_or_nondict_section_preserves_failure_and_unknown(self):
        for raw in ({}, {"ub4_r6_legacy_empty_exit": None}, {"ub4_r6_legacy_empty_exit": []},
                    {"ub4_r6_legacy_empty_exit": "invalid section"}):
            for native_passed in (False, True):
                with self.subTest(raw=raw, native_passed=native_passed):
                    report, consistent = a.candidate_evidence({"implementation": "r3", "mode": "truth_assisted"},
                        raw, native_passed, body_reader=a.body_helpers.body_evidence,
                        typed_reader=a.typed_helpers.typed_evidence, projection_reader=lambda *args: [], legacy=None, epoch=None)
                    self.assertIs(consistent, not native_passed)
                    self.assertFalse(report["actual_D4_body_axis_execution_evidence"]["reported"])
                    self.assertIsNone(report["typed_checkpoint_evidence"])
                    self.assertIsNone(report["D4_successful_typed_controls_and_postconditions_recomputed"])
                    self.assertTrue(report["typed_unknown_not_imputed_zero_or_success"])

    def test_actual_RGB_reader_missing_or_invalid_section_preserves_failure_and_unknown(self):
        for raw in ({}, {"ub4_r6_postplacement_rgb_reference": None}, {"ub4_r6_postplacement_rgb_reference": []},
                    {"ub4_r6_postplacement_rgb_reference": {}}, {"ub4_r6_postplacement_rgb_reference": {"events": None}}):
            for native_passed in (False, True):
                with self.subTest(raw=raw, native_passed=native_passed):
                    report, consistent = a.candidate_evidence({"implementation": "r3", "mode": "rgb_physical"},
                        raw, native_passed, body_reader=a.body_helpers.body_evidence,
                        typed_reader=a.typed_helpers.typed_evidence, projection_reader=a.c_helpers.projection_evidence,
                        legacy=None, epoch=None)
                    self.assertIs(consistent, not native_passed)
                    self.assertIsNone(report["typed_checkpoint_evidence"])
                    self.assertIsNone(report["RGB_projection_epoch_summaries"])
                    self.assertFalse(report["RGB_projection_evidence_valid_for_completed_targets"])
                    self.assertTrue(report["RGB_epoch_evidence_unavailable_or_invalid_section_unknown_not_zero"])

    def test_closed_D4_development_external_pin_producer_and_acceptance_are_mandatory(self):
        from validate_publication_support_r6 import NormativeFixture
        fixture = NormativeFixture()
        name = a.publication_helpers.DEVELOPMENT_LEDGER
        positive = fixture.read(name)
        positive["audit_source_sha256"] = a.HELPER_PINS["audit_finalD4_414_fixed16_r6.py"]
        pin = "c" * 64
        for mutation in ("valid", "wrong_external_pin", "wrong_producer", "native_only", "typed_false", "repeat_false", "wrong_selected_batch", "missing_ledger_binding"):
            ledger = deepcopy(positive)
            binding = {"passed": True, "independent_ledger": name, "files_sha256": {name: pin},
                "fixed16": {"summary": "output/research/ub4_r6/development/finalD4_414_fixed16_v1/summary.json"}}
            expected = pin
            if mutation == "wrong_external_pin": expected = "d" * 64
            elif mutation == "wrong_producer": ledger["audit_source_sha256"] = "f" * 64
            elif mutation == "native_only": del ledger["full16_candidate_acceptance_observed"]
            elif mutation == "typed_false": ledger["all_expected_typed_branches_observed"] = False
            elif mutation == "repeat_false": ledger["102679_independent_hash_and_delay_repeats"]["exact_common_equal"] = False
            elif mutation == "wrong_selected_batch": binding["fixed16"]["summary"] = "old/summary.json"
            elif mutation == "missing_ledger_binding": binding["files_sha256"] = {}
            call = lambda: a.development_identity({}, expected, binder=lambda *args: binding,
                reader=lambda *args: ledger, digest=lambda *args: pin)
            with self.subTest(mutation=mutation):
                if mutation == "valid": self.assertEqual(call()["external_ledger_sha256"], pin)
                else:
                    with self.assertRaises(ValueError): call()

    def test_unknown_successes_stay_null(self):
        result = a.method_counts([{"spec": {"implementation": "r2"}, "original_native_qualified": False,
            "original_metrics": {"successes": None}}])
        self.assertIsNone(result["r2"]["objects_successful"])
        self.assertEqual(result["r2"]["unknown_success_metric_count"], 1)

    def test_post_row_raw_or_wrapper_drift_is_rejected_at_final_close(self):
        label = "synthetic_closed"
        files = {(folder, label + suffix): a.s.digest({"symbolic_original": key})
            for key, (folder, suffix) in a.ARTIFACT_SUFFIXES.items()}
        row = {"spec": {"label": label}, "artifact_sha256": {key: files[folder, label + suffix]
            for key, (folder, suffix) in a.ARTIFACT_SUFFIXES.items()}}
        self.assertTrue(a.original_artifacts_still_exact([row], lambda folder, name: files.get((folder, name))))
        for key in ("raw", "native", "completion", "wrapper_log"):
            for mutation in ("removed", "changed"):
                changed = dict(files)
                folder, suffix = a.ARTIFACT_SUFFIXES[key]
                if mutation == "removed": del changed[folder, label + suffix]
                else: changed[folder, label + suffix] = "f" * 64
                with self.subTest(key=key, mutation=mutation):
                    self.assertFalse(a.original_artifacts_still_exact([row], lambda folder, name: changed.get((folder, name))))

    def test_actual_frozen_aggregate_accepts_faithful_baseline_failure_only(self):
        # Imports the frozen pure aggregate, never any Env or simulator.
        import validation_ub4_r6 as v
        cases = synthetic_cases()
        protocol = {"cases": cases, "dataset_role": a.FORMAL_ROLE}
        rows = [{"spec": spec, "native_passed": spec["implementation"] == "r3",
            "native_summary": {"successes": 3 if spec["implementation"] == "r3" else 2},
            "native_task_complete": spec["implementation"] == "r3", "supervision_passed": True,
            "strict_wall_passed": True, "R6_plan_byte_identity_before_and_after": True} for spec in cases]
        power = {name: True for name in ("request_succeeded", "clear_succeeded", "same_thread_clear")}
        first = v.aggregate(protocol, rows, {"passed": True}, power)
        self.assertTrue(first["passed"])
        self.assertFalse(first["all_native_cases_qualified_observation"])
        rows[1]["native_passed"] = False
        self.assertFalse(v.aggregate(protocol, rows, {"passed": True}, power)["passed"])

    def test_new_auditor_and_test_are_outside414_AST_closure(self):
        import validation_ub4_r6 as v
        closure = v.local_source_closure()
        self.assertEqual(len(closure), 414)
        self.assertNotIn(Path(a.__file__).name, closure)
        self.assertNotIn(Path(__file__).name, closure)
        self.assertFalse(a.OUT.exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError("Preserve prior pure contract proof")
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    if args.output:
        a.s.save(args.output, {"role": "small_in_memory_auditor_contract_fixtures_not_a_real_formal_protocol_or_ledger",
            "passed": result.wasSuccessful(), "tests_run": result.testsRun,
            "failures": len(result.failures), "errors": len(result.errors),
            "auditor_sha256": a.s.sha(a.__file__), "test_sha256": a.s.sha(__file__),
            "frozen_helper_sha256": a.HELPER_PINS, "real_audit_ledger_created": a.OUT.exists(),
            "main_definition_module_present_in_this_pure_test_process": "main" in sys.modules,
            "MuJoCo_Env_model_MjData_FK_physics_render_worker_or_new_seed_created": False})
    if not result.wasSuccessful():
        raise SystemExit(1)
